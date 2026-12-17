"""Streamlit网页版 吃谷图片多颜色文字提取工具｜橙白主题"""
import os
import io
import sys
import base64
import hashlib
from pathlib import Path

# 确保项目根目录在模块搜索路径中，便于导入 core 包
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv
from openai import OpenAI
from PIL import Image
import streamlit as st
from streamlit_image_coordinates import streamlit_image_coordinates

from core import db

# 程序启动即初始化数据库（自动创建 data 目录与数据表，不清空旧历史）
db.init_db()

# -------------------------- 页面配置 & 橙白色调CSS --------------------------
st.set_page_config(
    page_title="吃谷名单提取器",
    page_icon="📦",
    layout="wide"
)
# 橙白自定义样式：primary 按钮橙底白字（用于当前选中页高亮），secondary 按钮白底橙字
custom_css = """
<style>
    .stApp {
        background-color: #fffaf5;
    }
    .block-container {
        padding-top: 2rem;
    }
    h1, h2, h3 {
        color: #ff782b;
    }
    .stButton>button {
        border: 1px solid #ff782b;
        border-radius: 10px;
        font-weight: 600;
    }
    /* 未选中的导航按钮：白底橙字 */
    .stButton>button[kind="secondary"],
    .stButton>button[data-testid="stBaseButton-secondary"] {
        background-color: #ffffff;
        color: #ff782b;
    }
    .stButton>button[kind="secondary"]:hover,
    .stButton>button[data-testid="stBaseButton-secondary"]:hover {
        background-color: #ffe9d9;
        color: #ff782b;
        border-color: #ff782b;
    }
    /* 当前选中的导航按钮：橙底白字 */
    .stButton>button[kind="primary"],
    .stButton>button[data-testid="stBaseButton-primary"] {
        background-color: #ff782b;
        color: #ffffff;
    }
    .stButton>button[kind="primary"]:hover,
    .stButton>button[data-testid="stBaseButton-primary"]:hover {
        background-color: #ff9455;
        color: #ffffff;
        border-color: #ff9455;
    }
</style>
"""
st.markdown(custom_css, unsafe_allow_html=True)

# -------------------------- 加载API配置 --------------------------
load_dotenv(Path(__file__).with_name(".env"), override=False)
required = ("COURSE_API_KEY", "COURSE_BASE_URL", "COURSE_MODEL")
missing = [name for name in required if not os.environ.get(name, "").strip()]
if missing:
    st.error(f"缺少API配置：{','.join(missing)}，请检查.env文件")
    st.stop()

client = OpenAI(
    api_key=os.environ["COURSE_API_KEY"],
    base_url=os.environ["COURSE_BASE_URL"],
    timeout=60.0,  # 🔴 从30秒 → 60秒超时
    max_retries=1, # 🔴 增加一次自动重试
)
model = os.environ["COURSE_MODEL"]

# -------------------------- 核心函数 --------------------------
def build_color_mask(pil_image, hex_colors, color_tolerance=30):
    """把命中任一选中颜色容差范围的像素转为白色，其余转为黑色"""
    target_rgbs = []
    for hex_color in hex_colors:
        hex_code = hex_color.lstrip("#")
        target_rgbs.append(tuple(int(hex_code[i:i + 2], 16) for i in (0, 2, 4)))

    src = pil_image.convert("RGB")
    width, height = src.size
    mask_data = []
    for pixel in src.getdata():
        matched = any(
            max(
                abs(pixel[0] - target_rgb[0]),
                abs(pixel[1] - target_rgb[1]),
                abs(pixel[2] - target_rgb[2]),
            ) <= color_tolerance
            for target_rgb in target_rgbs
        )
        mask_data.append((255, 255, 255) if matched else (0, 0, 0))

    mask_img = Image.new("RGB", (width, height))
    mask_img.putdata(mask_data)
    return mask_img


def get_clicked_hex_color(pil_image, click_data):
    """校验组件点击数据，按显示尺寸换算坐标并读取原图颜色"""
    if not isinstance(click_data, dict):
        raise ValueError("未返回有效点击数据")

    x = float(click_data["x"])
    y = float(click_data["y"])
    display_width = float(click_data["width"])
    display_height = float(click_data["height"])
    if display_width <= 0 or display_height <= 0:
        raise ValueError("图片显示尺寸无效")
    if not (0 <= x < display_width and 0 <= y < display_height):
        raise ValueError("点击坐标超出图片范围")

    src = pil_image.convert("RGB")
    original_x = min(src.width - 1, int(x * src.width / display_width))
    original_y = min(src.height - 1, int(y * src.height / display_height))
    red, green, blue = src.getpixel((original_x, original_y))
    return f"#{red:02X}{green:02X}{blue:02X}"


def extract_text_from_image(pil_image, hex_colors, color_tolerance=30):
    """提取全部选中颜色对应的文字，沿用黑底白字掩码进行模型识别"""
    mask_img = build_color_mask(pil_image, hex_colors, color_tolerance)
    # 🔴 限制掩码图长边最大1024px，压缩图片体积，减少base64大小，解决超时！
    max_long_edge = 1024
    if max(mask_img.size) > max_long_edge:
        mask_img.thumbnail((max_long_edge, max_long_edge))

    buffered = io.BytesIO()
    mask_img.save(buffered, format="PNG")
    data_url = "data:image/png;base64," + base64.b64encode(buffered.getvalue()).decode()

    vision_resp = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": "你是文字识别助手。图片背景黑色，只有白色文字。识别全部白色条目，包含中文、英文（如DAI），每个名称单独一行输出，不要编号、不要解释、不要重复。图片上所有白色标签文字都要提取，不要漏掉短英文单词。"
            },
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "列出图内所有白色文字名称，每条单独一行，不要漏掉英文名字。"},
                    {"type": "image_url", "image_url": {"url": data_url}},
                ],
            },
        ],
    )
    raw_text = vision_resp.choices[0].message.content
    items = []
    for line in raw_text.splitlines():
        line = line.strip()
        if not line:
            continue
        for prefix in ("-", "、", "·", "*", "【", "】"):
            line = line.replace(prefix, " ")
        line = line.lstrip("0123456789.() ").strip()
        if line and line not in items:
            items.append(line)
    # 同时返回本次识别所用掩码图的 PNG 字节，供名单结果页做图片对比
    return items, buffered.getvalue()


def format_name_list(name_list):
    """沿用原有名单格式，图片序号不进入名单文本"""
    output_lines = ["吃谷名单："]
    if name_list:
        for idx, name in enumerate(name_list, start=1):
            output_lines.append(f"{idx}.{name}")
    else:
        output_lines.append("无")
    return "\n".join(output_lines)


def process_image_item(file_info, sequence, selected_colors, tolerance, mode):
    """独立处理一张图片，失败结果不会中断同批其他图片"""
    source_bytes = file_info["data"]
    filename = file_info.get("name") or f"第{sequence}张图片.png"
    digest = hashlib.sha256(source_bytes).hexdigest()[:16]
    item_id = f"{mode}_{sequence}_{digest}"
    source_png = b""
    try:
        with Image.open(io.BytesIO(source_bytes)) as opened_image:
            pil_img = opened_image.copy()
        original_png = io.BytesIO()
        pil_img.save(original_png, format="PNG")
        source_png = original_png.getvalue()
        name_list, mask_png = extract_text_from_image(
            pil_img,
            selected_colors,
            color_tolerance=tolerance,
        )
        final_text = format_name_list(name_list)
    except Exception as e:
        return {
            "item_id": item_id,
            "sequence": sequence,
            "filename": filename,
            "source_image_png": source_png,
            "mask_image_png": b"",
            "ai_original_text": "",
            "edit_draft_text": "",
            "status": "error",
            "error": str(e) or e.__class__.__name__,
            "saved_record_id": None,
        }
    return {
        "item_id": item_id,
        "sequence": sequence,
        "filename": filename,
        "source_image_png": source_png,
        "mask_image_png": mask_png,
        "ai_original_text": final_text,
        "edit_draft_text": final_text,
        "status": "success",
        "error": "",
        "saved_record_id": None,
    }


def set_extraction_results(results, mode):
    """替换本轮结果，并在结果控件尚未渲染时初始化各张草稿"""
    st.session_state["extraction_results"] = results
    st.session_state["extraction_mode"] = mode
    for result in results:
        draft_key = f"edit_draft_widget_{result['item_id']}"
        if result["status"] == "success":
            st.session_state[draft_key] = result["edit_draft_text"]
        else:
            st.session_state.pop(draft_key, None)


def sync_result_drafts():
    """在切页或保存前同步每张图片最新的编辑内容"""
    for result in st.session_state.get("extraction_results", []):
        draft_key = f"edit_draft_widget_{result['item_id']}"
        if result["status"] == "success" and draft_key in st.session_state:
            result["edit_draft_text"] = st.session_state[draft_key]


def clear_single_upload():
    """清空单张上传及其取色状态，不清空已经提取的结果"""
    st.session_state.pop("uploader", None)
    st.session_state["uploaded_png"] = b""
    st.session_state["uploaded_filename"] = ""
    st.session_state["picker_image_key"] = ""
    st.session_state["picked_color"] = None
    st.session_state["last_processed_click"] = None


def clear_batch_upload():
    """清空批量上传及参考图状态，不清空已经提取的结果"""
    st.session_state.pop("batch_uploader", None)
    st.session_state.pop("batch_reference_index", None)
    st.session_state["batch_uploads"] = []
    st.session_state["picker_image_key"] = ""
    st.session_state["picked_color"] = None
    st.session_state["last_processed_click"] = None


def render_result_card(result):
    """渲染一张图片的原图、掩码、名单、保存和下载，状态互不共用"""
    sequence = result["sequence"]
    item_id = result["item_id"]
    with st.container(border=True):
        st.markdown(f"### 第 {sequence} 张｜{result['filename']}")
        if result["status"] != "success":
            st.error(f"本张提取失败：{result['error']}")
            if result.get("source_image_png"):
                st.image(
                    io.BytesIO(result["source_image_png"]),
                    caption=f"第 {sequence} 张原图",
                    width="stretch",
                )
            return

        original_col, mask_col = st.columns(2)
        original_col.image(
            io.BytesIO(result["source_image_png"]),
            caption=f"第 {sequence} 张原图",
            width="stretch",
        )
        mask_col.image(
            io.BytesIO(result["mask_image_png"]),
            caption=f"第 {sequence} 张颜色掩码图",
            width="stretch",
        )

        with st.expander("🔍 本张 AI 原始识别结果（只读）", expanded=False):
            st.code(result["ai_original_text"], language="text")

        draft_key = f"edit_draft_widget_{item_id}"
        if draft_key not in st.session_state:
            st.session_state[draft_key] = result["edit_draft_text"]
        st.text_area(
            "✏️ 本张可编辑名单（修改不会重新调用 AI）",
            height=300,
            key=draft_key,
        )
        result["edit_draft_text"] = st.session_state[draft_key]

        saved_record_id = result.get("saved_record_id")
        if st.button(
            f"✅ 保存第 {sequence} 张名单到历史",
            type="primary",
            disabled=saved_record_id is not None,
            key=f"save_to_history_{item_id}",
        ):
            ai_text = result["ai_original_text"]
            edit_text = result["edit_draft_text"]
            if not edit_text.strip():
                st.warning("名单内容为空，无法保存")
            elif not ai_text.strip():
                st.warning("本张还没有成功完成 AI 识别，无法保存")
            elif not result.get("mask_image_png"):
                st.warning("本张掩码图不可用，无法保存")
            else:
                try:
                    record_id = db.save_record(
                        ai_text,
                        edit_text,
                        result["source_image_png"],
                        mask_png=result["mask_image_png"],
                        source_sequence=sequence,
                        source_filename=result["filename"],
                    )
                except Exception as e:
                    st.error(f"保存失败，请重试：{e}")
                else:
                    try:
                        db.save_corrections(db.extract_corrections(ai_text, edit_text))
                    except Exception:
                        pass
                    result["saved_record_id"] = record_id
                    st.toast(f"第 {sequence} 张已成功保存到历史")
                    st.rerun()
        if saved_record_id is not None:
            st.caption(f"已保存到历史记录 #{saved_record_id}")

        st.divider()
        if st.checkbox("✅ 生成本张 TXT 文档下载", key=f"export_txt_{item_id}"):
            st.download_button(
                label=f"📥 下载第 {sequence} 张吃谷名单.txt",
                data=result["edit_draft_text"].encode("utf-8"),
                file_name=f"第{sequence}张_吃谷名单.txt",
                mime="text/plain",
                key=f"download_txt_{item_id}",
            )


def format_record_header(record):
    """历史标题保留原批次内序号和文件名，旧记录的可空字段不影响展示"""
    parts = [f"#{record['id']}"]
    if record.get("source_sequence") is not None:
        parts.append(f"第 {record['source_sequence']} 张")
    if record.get("source_filename"):
        parts.append(record["source_filename"])
    parts.append(f"保存时间：{record['created_at']}")
    return " ｜ ".join(parts)


def render_record_detail(record):
    """只读展示一条历史记录自己的原图、掩码和名单"""
    original_col, mask_col = st.columns(2)
    image_path = record.get("image_path")
    image_file = db.PROJECT_ROOT / image_path if image_path else None
    if image_file is not None and image_file.is_file():
        original_col.image(
            str(image_file),
            caption="原始上传图片",
            width="stretch",
        )
    else:
        original_col.warning("原图文件不存在")

    mask_path = record.get("mask_image_path")
    mask_file = db.PROJECT_ROOT / mask_path if mask_path else None
    if mask_file is not None and mask_file.is_file():
        mask_col.image(
            str(mask_file),
            caption="颜色掩码图",
            width="stretch",
        )
    elif not mask_path:
        mask_col.warning("旧记录未保存掩码图")
    else:
        mask_col.warning("掩码图文件不存在")

    st.markdown("AI 原始识别文本：")
    st.code(record.get("ai_original_text") or "", language="text")
    st.markdown("用户编辑后的名单文本：")
    st.code(record.get("edit_draft_text") or "", language="text")

# -------------------------- 删除历史记录确认弹窗 --------------------------
@st.dialog("确认删除")
def confirm_delete_record_dialog(record_id):
    """删除单条历史记录的二次确认弹窗：确认后删除该条并刷新列表，取消不做任何改动"""
    st.write("确定要删除这条历史记录吗？删除后记录将永久清除，无法恢复。")
    col_confirm, col_cancel = st.columns(2)
    if col_confirm.button("确认删除", type="primary", key="confirm_delete_record_btn"):
        try:
            deleted = db.delete_record(record_id)
        except Exception as e:
            st.error(f"删除失败，请重试：{e}")
            return
        st.session_state["pending_delete_id"] = None
        # 清理该条记录可能残留的控件状态，避免控件键指向已删除的记录
        st.session_state.pop(f"history_detail_{record_id}", None)
        st.session_state.pop(f"t07_detail_{record_id}", None)
        if deleted:
            st.session_state["history_flash"] = ("success", "已删除该条历史记录")
        else:
            st.session_state["history_flash"] = ("warning", "该记录不存在或已被删除")
        st.rerun()
    if col_cancel.button("取消", key="cancel_delete_record_btn"):
        st.session_state["pending_delete_id"] = None
        st.rerun()


# -------------------------- 提取成功提示弹窗 --------------------------
@st.dialog("提取成功")
def extract_success_dialog():
    """提取成功后提示弹窗：点击按钮关闭弹窗并跳转到名单结果页"""
    st.write("✅ 图片已提取成功")
    if st.button(
        "查看名单结果",
        type="primary",
        key="extract_success_go_btn",
        width="stretch",
    ):
        st.session_state["current_page"] = "results"
        st.rerun()


@st.dialog("批量提取完成")
def batch_extract_success_dialog(success_count, failure_count):
    """批量任务全部结束后汇总提示，并沿用按钮跳转到结果页"""
    st.write(f"处理完成：成功 {success_count} 张，失败 {failure_count} 张")
    if st.button(
        "查看分批名单结果",
        type="primary",
        key="batch_extract_success_go_btn",
        width="stretch",
    ):
        st.session_state["current_page"] = "results"
        st.rerun()


# -------------------------- session_state 初始化 --------------------------
# 分页导航：当前所在页面（extract=图片提取 / results=名单结果 / history=历史记录）
if "current_page" not in st.session_state:
    st.session_state["current_page"] = "extract"
# 每张图片都有独立结果项；单张模式等价于只有一项的列表
if "extraction_results" not in st.session_state:
    st.session_state["extraction_results"] = []
if "extraction_mode" not in st.session_state:
    st.session_state["extraction_mode"] = "single"
# T07 检索：最近一次提交的关键词
if "t07_keyword" not in st.session_state:
    st.session_state["t07_keyword"] = ""
# T07 检索：是否已提交过检索（用于 rerun 后保持结果）
if "t07_has_searched" not in st.session_state:
    st.session_state["t07_has_searched"] = False
# 上传图片的字节缓存：切换页面后返回【图片提取】仍可预览、继续提取
if "uploaded_png" not in st.session_state:
    st.session_state["uploaded_png"] = b""
if "uploaded_filename" not in st.session_state:
    st.session_state["uploaded_filename"] = ""
# 批量上传缓存：每项包含 name 和原始 data，切页后仍可继续提取
if "batch_uploads" not in st.session_state:
    st.session_state["batch_uploads"] = []
# 颜色容差：切换页面后保留上次设置，统一作用于所有选中颜色
if "tolerance" not in st.session_state:
    st.session_state["tolerance"] = 30
# 默认保留白色条目，确保原有用法不变；每个条目使用稳定ID供单独删除
if "color_entries" not in st.session_state:
    st.session_state["color_entries"] = [{"id": 0, "hex": "#FFFFFF"}]
if "next_color_id" not in st.session_state:
    st.session_state["next_color_id"] = 1
if "picked_color" not in st.session_state:
    st.session_state["picked_color"] = None
# 图片内容标识用于隔离不同图片的组件状态，点击时间用于忽略残留点击结果
if "picker_image_key" not in st.session_state:
    st.session_state["picker_image_key"] = ""
if "last_processed_click" not in st.session_state:
    st.session_state["last_processed_click"] = None

# 本页待确认删除的记录 id：非空时弹出删除确认弹窗
if "pending_delete_id" not in st.session_state:
    st.session_state["pending_delete_id"] = None
# 删除操作结果提示：rerun 后在本页顶部展示一次
if "history_flash" not in st.session_state:
    st.session_state["history_flash"] = None
# 切换页面时先同步所有分块草稿，避免最后一次编辑因切页丢失
sync_result_drafts()
if "tolerance_widget" in st.session_state:
    st.session_state["tolerance"] = st.session_state["tolerance_widget"]

# -------------------------- 页面标题 --------------------------
st.title("📦 吃谷名单提取器")
st.markdown("橙白工具｜支持单张和批量上传，逐张提取所选颜色字体的人名")

# ==================== 顶部导航：三个页面按钮，当前页高亮 ====================
NAV_PAGES = (
    ("extract", "① 图片提取"),
    ("results", "② 名单结果"),
    ("history", "③ 历史记录"),
)
nav_cols = st.columns(len(NAV_PAGES))
for nav_col, (page_key, page_label) in zip(nav_cols, NAV_PAGES):
    is_active = st.session_state["current_page"] == page_key
    if nav_col.button(
        page_label,
        key=f"nav_{page_key}",
        # 当前页用 primary（橙底白字），其余用 secondary（白底橙字）
        type="primary" if is_active else "secondary",
        width="stretch",
    ):
        if not is_active:
            st.session_state["current_page"] = page_key
            # 离开历史页时清除上次删除的结果提示
            st.session_state["history_flash"] = None
            st.rerun()

current_page = st.session_state["current_page"]

# ==================== 页面一：图片提取模块 ====================
if current_page == "extract":
    st.subheader("① 图片提取模块")

    col_left, col_right = st.columns([1, 1])
    with col_left:
        uploaded_file = st.file_uploader("上传图片", type=["png", "jpg", "jpeg"], key="uploader")
        if uploaded_file is not None:
            # 缓存字节：切换页面后返回本页仍可看到原图并继续提取
            st.session_state["uploaded_png"] = uploaded_file.getvalue()
            st.session_state["uploaded_filename"] = uploaded_file.name

        batch_uploaded_files = st.file_uploader(
            "批量上传图片（可一次选择多张）",
            type=["png", "jpg", "jpeg"],
            accept_multiple_files=True,
            key="batch_uploader",
        )
        if batch_uploaded_files:
            st.session_state["batch_uploads"] = [
                {"name": file.name, "data": file.getvalue()}
                for file in batch_uploaded_files
            ]

    current_png = st.session_state["uploaded_png"]
    current_batch_files = st.session_state["batch_uploads"]
    has_upload_conflict = bool(current_png and current_batch_files)
    with col_left:
        clear_single_col, clear_batch_col = st.columns(2)
        if current_png:
            clear_single_col.button(
                "清空单张图片",
                key="clear_single_upload_btn",
                on_click=clear_single_upload,
                width="stretch",
            )
        if current_batch_files:
            clear_batch_col.button(
                "清空批量图片",
                key="clear_batch_upload_btn",
                on_click=clear_batch_upload,
                width="stretch",
            )
            st.caption(f"批量列表已保留 {len(current_batch_files)} 张图片")
        if has_upload_conflict:
            st.warning("单张和批量上传不能同时提取，请先清空其中一种图片。")

    if has_upload_conflict:
        active_mode = None
    elif current_batch_files:
        active_mode = "batch"
    elif current_png:
        active_mode = "single"
    else:
        active_mode = None

    reference_index = 0
    if active_mode == "batch":
        with col_left:
            saved_reference_index = st.session_state.get("batch_reference_index", 0)
            if (
                not isinstance(saved_reference_index, int)
                or not 0 <= saved_reference_index < len(current_batch_files)
            ):
                saved_reference_index = 0
                st.session_state["batch_reference_index"] = 0
            st.selectbox(
                "批量取色参考图（颜色配置应用于本批全部图片）",
                options=list(range(len(current_batch_files))),
                format_func=lambda index: (
                    f"第 {index + 1} 张｜{current_batch_files[index]['name']}"
                ),
                key="batch_reference_index",
            )
            reference_index = st.session_state["batch_reference_index"]

    picker_png = b""
    picker_filename = ""
    if active_mode == "single":
        picker_png = current_png
        picker_filename = st.session_state["uploaded_filename"] or "单张图片"
    elif active_mode == "batch":
        picker_file = current_batch_files[reference_index]
        picker_png = picker_file["data"]
        picker_filename = picker_file["name"]

    click_data = None
    picker_failed = False
    image_key = ""
    pil_preview = None
    preview_error = ""
    if picker_png:
        content_key = hashlib.sha256(picker_png).hexdigest()[:16]
        image_key = f"{active_mode}_{reference_index + 1}_{content_key}"
        if st.session_state["picker_image_key"] != image_key:
            st.session_state["picker_image_key"] = image_key
            st.session_state["picked_color"] = None
            st.session_state["last_processed_click"] = None
        try:
            with Image.open(io.BytesIO(picker_png)) as opened_preview:
                pil_preview = opened_preview.convert("RGB")
        except Exception as e:
            preview_error = str(e) or e.__class__.__name__

    with col_right:
        if preview_error:
            st.error(f"无法读取取色参考图：{preview_error}")
        elif pil_preview is not None:
            if active_mode == "batch":
                preview_caption = f"批量第 {reference_index + 1} 张｜{picker_filename}"
            else:
                preview_caption = f"单张原图｜{picker_filename}"
            try:
                click_data = streamlit_image_coordinates(
                    pil_preview,
                    width="stretch",
                    key=f"color_picker_{image_key}",
                    cursor="crosshair",
                )
                st.caption(preview_caption)
                st.caption("点击图片取色；若未显示颜色，请点击左侧“重新读取取色结果”。")
            except Exception:
                picker_failed = True
                st.image(pil_preview, caption=preview_caption, width="stretch")
                st.warning("暂未获取到取色坐标，请重新点击图片；若多次无响应，请切换页面后返回再试。")

            if click_data is not None:
                try:
                    picked_color = get_clicked_hex_color(pil_preview, click_data)
                    click_token = click_data.get("unix_time")
                    if click_token is None:
                        click_token = (
                            click_data["x"], click_data["y"],
                            click_data["width"], click_data["height"],
                        )
                except Exception:
                    st.warning("暂未获取到取色坐标，请重新点击图片；若多次无响应，请切换页面后返回再试。")
                else:
                    if click_token != st.session_state["last_processed_click"]:
                        st.session_state["picked_color"] = picked_color
                        st.session_state["last_processed_click"] = click_token

    with col_left:
        if pil_preview is not None:
            st.markdown("**吸管取色**")
            picked_color = st.session_state["picked_color"]
            if picked_color:
                st.markdown(
                    f"<div style='display:flex;align-items:center;gap:8px;'>"
                    f"<span style='width:28px;height:28px;border:1px solid #ccc;"
                    f"border-radius:4px;background:{picked_color};'></span>"
                    f"<span>{picked_color}</span></div>",
                    unsafe_allow_html=True,
                )
            else:
                st.caption("点击右侧图片后，这里会显示拾取的颜色。")

            if st.button("添加此颜色", key="add_picked_color", disabled=not picked_color):
                if any(entry["hex"] == picked_color for entry in st.session_state["color_entries"]):
                    st.warning("该颜色已添加")
                else:
                    st.session_state["color_entries"].append({
                        "id": st.session_state["next_color_id"],
                        "hex": picked_color,
                    })
                    st.session_state["next_color_id"] += 1
                    st.rerun()

            if st.button("重新读取取色结果", key="retry_color_pick"):
                if picker_failed or click_data is None:
                    st.warning("暂未获取到取色坐标，请重新点击图片；若多次无响应，请切换页面后返回再试。")

        st.markdown("**待识别颜色**")
        if not st.session_state["color_entries"]:
            st.caption("请通过图片取色并添加至少一个颜色。")
        for color_entry in list(st.session_state["color_entries"]):
            swatch_col, hex_col, delete_col = st.columns([1, 2, 2])
            swatch_col.markdown(
                f"<div style='width:28px;height:28px;border:1px solid #ccc;"
                f"border-radius:4px;background:{color_entry['hex']};'></div>",
                unsafe_allow_html=True,
            )
            hex_col.write(color_entry["hex"])
            if delete_col.button("删除", key=f"delete_color_{color_entry['id']}"):
                st.session_state["color_entries"] = [
                    entry for entry in st.session_state["color_entries"]
                    if entry["id"] != color_entry["id"]
                ]
                st.rerun()

        tolerance = st.slider(
            "颜色容差",
            min_value=10,
            max_value=60,
            value=st.session_state["tolerance"],
            help="识别不全就调大，杂字多就调小",
            key="tolerance_widget",
        )
        st.caption("容差对全部选中颜色生效")
        st.session_state["tolerance"] = st.session_state["tolerance_widget"]
        single_run_btn = st.button(
            "开始提取名单",
            type="primary",
            key="run_single_extract",
            disabled=has_upload_conflict,
        )
        batch_run_btn = st.button(
            "开始批量提取名单",
            type="primary",
            key="run_batch_extract",
            disabled=has_upload_conflict,
            width="stretch",
        )

    # ========== 单张识别：成功后才替换旧结果，失败不覆盖上一轮 ==========
    if has_upload_conflict:
        pass
    elif single_run_btn and not current_png:
        st.warning("请先上传图片！")
    elif single_run_btn and not st.session_state["color_entries"]:
        st.warning("请先添加至少一个颜色！")
    elif single_run_btn:
        selected_colors = [entry["hex"] for entry in st.session_state["color_entries"]]
        with st.spinner("正在处理图片、调用模型识别，请稍等..."):
            result = process_image_item(
                {
                    "name": st.session_state["uploaded_filename"] or "单张图片.png",
                    "data": current_png,
                },
                1,
                selected_colors,
                tolerance,
                "single",
            )
        if result["status"] == "error":
            st.error(f"识别失败：{result['error']}")
        else:
            set_extraction_results([result], "single")
            extract_success_dialog()

    # ========== 批量识别：逐图独立调用，单张失败不中断后续任务 ==========
    elif batch_run_btn and not current_batch_files:
        st.warning("请先批量上传至少一张图片！")
    elif batch_run_btn and not st.session_state["color_entries"]:
        st.warning("请先添加至少一个颜色！")
    elif batch_run_btn:
        selected_colors = [entry["hex"] for entry in st.session_state["color_entries"]]
        task_files = [
            {"name": file["name"], "data": file["data"]}
            for file in current_batch_files
        ]
        batch_results = []
        total = len(task_files)
        progress = st.progress(0.0, text=f"准备处理 {total} 张图片")
        with st.spinner("正在逐张生成掩码并调用模型识别..."):
            for sequence, file_info in enumerate(task_files, start=1):
                progress.progress(
                    (sequence - 1) / total,
                    text=f"正在处理第 {sequence}/{total} 张｜{file_info['name']}",
                )
                batch_results.append(
                    process_image_item(
                        file_info,
                        sequence,
                        selected_colors,
                        tolerance,
                        "batch",
                    )
                )
        progress.progress(1.0, text=f"已完成 {total} 张图片的独立处理")
        set_extraction_results(batch_results, "batch")
        success_count = sum(
            result["status"] == "success" for result in batch_results
        )
        batch_extract_success_dialog(success_count, total - success_count)

# ==================== 页面二：名单结果模块 ====================
elif current_page == "results":
    st.subheader("② 名单结果模块")
    extraction_results = st.session_state.get("extraction_results", [])
    if not extraction_results:
        st.caption("暂无名单结果：请切换到【① 图片提取】页面上传图片并提取。")
    else:
        mode_label = "批量提取" if st.session_state["extraction_mode"] == "batch" else "单张提取"
        success_count = sum(
            result["status"] == "success" for result in extraction_results
        )
        st.caption(
            f"{mode_label}｜共 {len(extraction_results)} 张｜"
            f"成功 {success_count} 张｜失败 {len(extraction_results) - success_count} 张"
        )
        for result in extraction_results:
            render_result_card(result)

# ==================== 页面三：历史记录模块 ====================
elif current_page == "history":
    st.subheader("③ 历史记录模块")

    # 删除操作结果提示：保留到用户下一次操作（切页或再次删除）时清除
    history_flash = st.session_state.get("history_flash")
    if history_flash:
        flash_kind, flash_text = history_flash
        if flash_kind == "success":
            st.success(flash_text)
        else:
            st.warning(flash_text)


    # ========== 人名检索（只读，不改动 OCR/保存/历史逻辑） ==========
    st.markdown("**🔎 人名检索**")
    st.caption("按用户编辑后的名单文本模糊匹配人名，命中后展示整条历史记录")

    with st.form("t07_search_form", clear_on_submit=False):
        col_input, col_btn = st.columns([4, 1])
        keyword_input = col_input.text_input(
            "输入人名关键词（支持模糊匹配）",
            value=st.session_state.get("t07_keyword", ""),
            placeholder="例如：DAI",
            key="t07_keyword_input",
        )
        submitted = col_btn.form_submit_button("检索", type="primary")

    if submitted:
        keyword = keyword_input.strip()
        st.session_state["t07_keyword"] = keyword
        st.session_state["t07_has_searched"] = True
        if not keyword:
            st.warning("请输入人名关键词")

    if st.session_state.get("t07_has_searched") and st.session_state.get("t07_keyword"):
        try:
            matched_records = db.search_records(st.session_state["t07_keyword"])
        except Exception as e:
            matched_records = []
            st.error(f"检索失败：{e}")
        if not matched_records:
            st.info("没有找到匹配的人名记录")
        else:
            st.caption(f"共匹配到 {len(matched_records)} 条记录")
            for record in matched_records:
                st.markdown(f"**{format_record_header(record)}**")
                if st.checkbox("查看这条记录", key=f"t07_detail_{record['id']}"):
                    render_record_detail(record)
                st.divider()

    # ========== 历史保存的吃谷名单（只读，不调用AI、不修改会话数据） ==========
    st.divider()
    st.markdown("**📜 历史保存的吃谷名单**")
    with st.expander("📜历史保存的吃谷名单", expanded=False):
        try:
            history_records = db.get_records()
        except Exception as e:
            history_records = []
            st.error(f"读取历史记录失败：{e}")
        if not history_records:
            st.caption("暂无历史保存记录")
        else:
            for record in history_records:
                record_id = record["id"]
                header_col, action_col = st.columns([4, 1])
                header_col.markdown(f"**{format_record_header(record)}**")
                # 删除按钮只记录待删除 id 并 rerun，由确认弹窗决定是否真正删除
                if action_col.button("🗑 删除", key=f"delete_history_{record_id}"):
                    st.session_state["history_flash"] = None
                    st.session_state["pending_delete_id"] = record_id
                    st.rerun()
                if st.checkbox("查看这条记录", key=f"history_detail_{record_id}"):
                    render_record_detail(record)
                st.divider()

    # 有待删除记录时弹出确认框；同一时间只允许一个弹窗
    pending_delete_id = st.session_state.get("pending_delete_id")
    if pending_delete_id is not None:
        confirm_delete_record_dialog(pending_delete_id)
