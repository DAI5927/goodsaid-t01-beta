"""SQLite 持久化模块：保存/读取吃谷名单历史记录"""
import difflib
import re
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

# 数据库与历史原图固定路径：项目根目录/data
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_DIR = PROJECT_ROOT / "data"
DB_PATH = DB_DIR / "jobs.db"
GALLERY_DIR = DB_DIR / "gallery"

CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS gu_list (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT,
    ai_original_text TEXT,
    edit_draft_text TEXT,
    image_path TEXT,
    mask_image_path TEXT,
    source_sequence INTEGER,
    source_filename TEXT
)
"""

# 校对记忆词库：记录「OCR错字 -> 用户校对后的正确文字」，只增不删
CREATE_WORD_CORRECT_SQL = """
CREATE TABLE IF NOT EXISTS word_correct (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    wrong_text TEXT NOT NULL,
    right_text TEXT NOT NULL,
    create_time TEXT NOT NULL,
    UNIQUE(wrong_text, right_text)
)
"""

CREATE_WORD_CORRECT_INDEX_SQL = (
    "CREATE INDEX IF NOT EXISTS idx_word_correct_right "
    "ON word_correct(right_text)"
)


@contextmanager
def _get_conn():
    """数据库连接上下文：正常退出提交、异常回滚（with conn），退出后自动关闭连接"""
    conn = sqlite3.connect(DB_PATH)
    try:
        with conn:
            yield conn
    finally:
        conn.close()


def init_db():
    """初始化数据库与图片目录，保留旧历史并以可空字段完成兼容迁移"""
    DB_DIR.mkdir(parents=True, exist_ok=True)
    GALLERY_DIR.mkdir(parents=True, exist_ok=True)
    with _get_conn() as conn:
        conn.execute(CREATE_TABLE_SQL)
        columns = {
            row[1] for row in conn.execute("PRAGMA table_info(gu_list)").fetchall()
        }
        new_columns = (
            ("image_path", "TEXT"),
            ("mask_image_path", "TEXT"),
            ("source_sequence", "INTEGER"),
            ("source_filename", "TEXT"),
        )
        for column_name, column_type in new_columns:
            if column_name not in columns:
                conn.execute(
                    f"ALTER TABLE gu_list ADD COLUMN {column_name} {column_type}"
                )
        # 词库表与反查索引：幂等创建，不影响已有历史数据
        conn.execute(CREATE_WORD_CORRECT_SQL)
        conn.execute(CREATE_WORD_CORRECT_INDEX_SQL)


def save_record(
    ai_original_text,
    edit_draft_text,
    source_png,
    mask_png=b"",
    source_sequence=None,
    source_filename="",
):
    """独立保存一张图片的名单、原图和掩码，失败时回滚并清理本次文件"""
    now = datetime.now()
    created_at = now.isoformat(timespec="seconds")
    image_file = None
    mask_file = None
    GALLERY_DIR.mkdir(parents=True, exist_ok=True)
    try:
        with _get_conn() as conn:
            cursor = conn.execute(
                "INSERT INTO gu_list "
                "(created_at, ai_original_text, edit_draft_text, "
                "source_sequence, source_filename) VALUES (?, ?, ?, ?, ?)",
                (
                    created_at,
                    ai_original_text,
                    edit_draft_text,
                    source_sequence,
                    source_filename,
                ),
            )
            record_id = cursor.lastrowid
            timestamp = now.strftime("%Y%m%d%H%M%S%f")
            image_file = GALLERY_DIR / f"{record_id}_{timestamp}.png"
            image_file.write_bytes(source_png)
            image_path = image_file.relative_to(PROJECT_ROOT).as_posix()
            mask_image_path = None
            if mask_png:
                mask_file = GALLERY_DIR / f"{record_id}_{timestamp}_mask.png"
                mask_file.write_bytes(mask_png)
                mask_image_path = mask_file.relative_to(PROJECT_ROOT).as_posix()
            conn.execute(
                "UPDATE gu_list SET image_path = ?, mask_image_path = ? WHERE id = ?",
                (image_path, mask_image_path, record_id),
            )
            return record_id
    except Exception:
        if image_file is not None:
            image_file.unlink(missing_ok=True)
        if mask_file is not None:
            mask_file.unlink(missing_ok=True)
        raise


def get_records():
    """按保存时间倒序读取全部历史记录（参数化查询，只读）"""
    with _get_conn() as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT id, created_at, ai_original_text, edit_draft_text, image_path, "
            "mask_image_path, source_sequence, source_filename "
            "FROM gu_list ORDER BY id DESC"
        ).fetchall()
    return [dict(row) for row in rows]


def delete_record(record_id):
    """按 id 删除单条历史记录：返回是否实际删除

    - 仅删除 gu_list 中该 id 的一行，不改动其他记录与表结构
    - id 非法或记录不存在时返回 False，由页面容错提示，不抛异常
    """
    if isinstance(record_id, bool) or not isinstance(record_id, int):
        return False
    if record_id <= 0:
        return False
    with _get_conn() as conn:
        cursor = conn.execute("DELETE FROM gu_list WHERE id = ?", (record_id,))
        return cursor.rowcount == 1


# ---------------------- 校对记忆词库 ----------------------

# 句末/分隔标点：命中则视为短句而非人名，不入词库
_SENTENCE_PUNCT = frozenset("。！？；，,;：:")


def _normalize_name_lines(text):
    """把名单文本拆成名字序列：去空行/表头/行首序号与符号"""
    names = []
    for line in (text or "").splitlines():
        line = line.strip()
        if not line:
            continue
        if "吃谷名单" in line or line in ("名单：", "名单:"):
            continue
        # 去掉行首序号，如 1. / 1、 / 1) / 1．
        line = re.sub(r"^\d+\s*[.、)．]\s*", "", line)
        # 去掉行首符号
        line = line.lstrip("-*·•【】 ").strip()
        if not line:
            continue
        names.append(line)
    return names


def _is_name_like(name):
    """粗判是否像人名：非空、不超长、不含句末标点、非纯数字"""
    if not name or len(name) > 30:
        return False
    if any(ch in _SENTENCE_PUNCT for ch in name):
        return False
    if name.isdigit():
        return False
    return True


def _match_block_by_similarity(a_block, b_block, cutoff=0.5):
    """replace 块内两侧行数不等时，按相似度贪心配对，低于阈值跳过"""
    remaining = list(enumerate(b_block))
    matched = []
    for a in a_block:
        best_idx = None
        best_score = cutoff
        for idx, b in remaining:
            score = difflib.SequenceMatcher(None, a, b).ratio()
            if score >= best_score:
                best_score = score
                best_idx = idx
        if best_idx is None:
            continue
        matched.append((a, b_block[best_idx]))
        remaining = [(i, b) for i, b in remaining if i != best_idx]
    return matched


def extract_corrections(ai_text, edit_text):
    """对比 AI 原始文本与用户编辑文本，提取疑似人名错字对 (wrong, right)"""
    ai_names = _normalize_name_lines(ai_text)
    edit_names = _normalize_name_lines(edit_text)
    if not ai_names or not edit_names:
        return []
    pairs = []
    matcher = difflib.SequenceMatcher(a=ai_names, b=edit_names, autojunk=False)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag != "replace":
            # 纯新增/纯删除不产生映射
            continue
        a_block = ai_names[i1:i2]
        b_block = edit_names[j1:j2]
        if len(a_block) == len(b_block):
            candidates = zip(a_block, b_block)
        else:
            candidates = _match_block_by_similarity(a_block, b_block)
        for wrong, right in candidates:
            if wrong == right:
                continue
            if not _is_name_like(wrong) or not _is_name_like(right):
                continue
            pairs.append((wrong, right))
    # 保持顺序去重
    result = []
    seen = set()
    for pair in pairs:
        if pair in seen:
            continue
        seen.add(pair)
        result.append(pair)
    return result


def save_corrections(pairs):
    """批量写入词库；相同映射自动忽略，返回实际新增条数"""
    if not pairs:
        return 0
    create_time = datetime.now().isoformat(timespec="seconds")
    inserted = 0
    with _get_conn() as conn:
        for wrong, right in pairs:
            cursor = conn.execute(
                "INSERT OR IGNORE INTO word_correct "
                "(wrong_text, right_text, create_time) VALUES (?, ?, ?)",
                (wrong, right, create_time),
            )
            inserted += cursor.rowcount
    return inserted


def get_synonyms(keyword, limit=20):
    """返回检索同义词集合（含原词）：错字->正名、正名->历史错字，仅 1 跳"""
    keyword = (keyword or "").strip()
    if not keyword:
        return []
    with _get_conn() as conn:
        rights = [
            row[0]
            for row in conn.execute(
                "SELECT DISTINCT right_text FROM word_correct WHERE wrong_text = ?",
                (keyword,),
            ).fetchall()
        ]
        wrongs = [
            row[0]
            for row in conn.execute(
                "SELECT DISTINCT wrong_text FROM word_correct WHERE right_text = ?",
                (keyword,),
            ).fetchall()
        ]
    terms = [keyword]
    for term in rights + wrongs:
        if term and term not in terms:
            terms.append(term)
        if len(terms) >= limit:
            break
    return terms


def _like_pattern(term):
    """构造 LIKE 模式：转义 \\ % _，避免通配符误匹配全表"""
    escaped = term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    return f"%{escaped}%"


def search_records(keyword):
    """按用户编辑后的名单文本模糊检索人名，支持词库同义扩展（只读）

    - 只检索 edit_draft_text（校对后的名单），不检索 AI 原始识别文本
    - 关键词为空时直接返回空列表，不执行 SQL
    - 关键词先经 word_correct 词库做 1 跳同义扩展，再参与检索
    - 对 LIKE 通配符 % _ 及反斜杠做转义，避免误匹配全表
    """
    terms = get_synonyms(keyword)
    if not terms:
        return []
    patterns = [_like_pattern(term) for term in terms]
    clause = " OR ".join(["edit_draft_text LIKE ? ESCAPE '\\'"] * len(patterns))
    sql = (
        "SELECT id, created_at, ai_original_text, edit_draft_text, image_path, "
        "mask_image_path, source_sequence, source_filename "
        f"FROM gu_list WHERE {clause} ORDER BY id DESC"
    )
    with _get_conn() as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(sql, patterns).fetchall()
    return [dict(row) for row in rows]
