"""Streamlit网页版 吃谷图片白色文字提取工具｜橙白主题"""
import os
import io
import sys
import base64
from pathlib import Path

# 确保项目根目录在模块搜索路径中，便于导入 core 包
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv
from openai import OpenAI
from PIL import Image
import streamlit as st

from core import db

# 程序启动即初始化数据库（自动创建 data 目录与数据表，不清空旧历史）
db.init_db()

# -------------------------- 页面配置 & 橙白色调CSS --------------------------
st.set_page_config(
    page_title="吃谷名单提取器",
    page_icon="📦",
    layout="wide"
)
# 橙白自定义样式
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
        background-color: #ff782b;
        color: white;
        border: none;
    }
    .stButton>button:hover {
        background-color: #ff9455;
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
def extract_white_text_from_image(pil_image, hex_color="#FFFFFF", color_tolerance=30):
    """
    接收PIL图片对象，提取接近目标白色文字，生成名单
    :param pil_image: PIL Image对象
    :param hex_color: 目标色号 #FFFFFF
    :param color_tolerance: 颜色容差
    :return: 去重后的文字列表
    """
    hex_code = hex_color.lstrip("#")
    target_rgb = tuple(int(hex_code[i:i + 2], 16) for i in (0, 2, 4))
    src = pil_image.convert("RGB")
    width, height = src.size
    src_pixels = list(src.getdata())
    mask_data = []
    for p in src_pixels:
        r_diff = p[0] - target_rgb[0]
        g_diff = p[1] - target_rgb[1]
        b_diff = p[2] - target_rgb[2]
        # 改为最大通道差值，对小字白色标签更友好
        distance = max(abs(r_diff), abs(g_diff), abs(b_diff))
        if distance <= color_tolerance:
            mask_data.append(target_rgb)
        else:
            mask_data.append((0, 0, 0))

    mask_img = Image.new("RGB", (width, height))
    mask_img.putdata(mask_data)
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
    return items

# -------------------------- session_state 初始化 --------------------------
# AI 刚识别出来未经用户修改的原始文本
if "ai_original_text" not in st.session_state:
    st.session_state["ai_original_text"] = ""
# 用户手动编辑的草稿文本
if "edit_draft_text" not in st.session_state:
    st.session_state["edit_draft_text"] = ""
# 兼容保留（供已有引用不报错）
if "final_output_text" not in st.session_state:
    st.session_state["final_output_text"] = ""
# 当前成功识别所对应的原始上传图片（PNG 字节，不经过掩码或缩略处理）
if "source_image_png" not in st.session_state:
    st.session_state["source_image_png"] = b""
# 当前这轮结果是否已保存到历史（保存成功后按钮禁用，重新提取时重置）
if "saved_current" not in st.session_state:
    st.session_state["saved_current"] = False
# T07 检索：最近一次提交的关键词
if "t07_keyword" not in st.session_state:
    st.session_state["t07_keyword"] = ""
# T07 检索：是否已提交过检索（用于 rerun 后保持结果）
if "t07_has_searched" not in st.session_state:
    st.session_state["t07_has_searched"] = False

# -------------------------- 页面标题 --------------------------
st.title("📦 吃谷名单提取器")
st.markdown("橙白工具｜上传谷圈拍立得/吧唧汇总图，自动提取白色字体的人名")

# ==================== 模块一：图片提取模块 ====================
st.divider()
st.subheader("① 图片提取模块")

col_left, col_right = st.columns([1, 1])
with col_left:
    uploaded_file = st.file_uploader("上传图片", type=["png", "jpg", "jpeg"])
    tolerance = st.slider("颜色容差", min_value=10, max_value=60, value=30, help="识别不全就调大，杂字多就调小")
    run_btn = st.button("开始提取名单", type="primary")

with col_right:
    if uploaded_file is not None:
        img = Image.open(uploaded_file)
        st.image(img, caption="已上传原图", use_container_width=True)

# ========== 识别处理逻辑（结果写入 session_state，供模块二渲染） ==========
if run_btn and uploaded_file is not None:
    # 新一轮提取：重置保存标记，允许再次保存
    st.session_state["saved_current"] = False
    with st.spinner("正在处理图片、调用模型识别，请稍等..."):
        try:
            pil_img = Image.open(uploaded_file)
            name_list = extract_white_text_from_image(pil_img, "#FFFFFF", color_tolerance=tolerance)
            # 按固定格式输出
            output_lines = ["吃谷名单："]
            if name_list:
                for idx, name in enumerate(name_list, start=1):
                    output_lines.append(f"{idx}.{name}")
            else:
                output_lines.append("无")
            final_text = "\n".join(output_lines)
            original_png = io.BytesIO()
            pil_img.save(original_png, format="PNG")
            st.session_state["source_image_png"] = original_png.getvalue()
            # 🔴 同时写入三个状态：AI原始 / 编辑草稿 / 兼容字段
            st.session_state["ai_original_text"] = final_text
            st.session_state["edit_draft_text"] = final_text
            st.session_state["final_output_text"] = final_text
        except Exception as e:
            st.error(f"识别失败：{e}")

elif run_btn and uploaded_file is None:
    st.warning("请先上传图片！")

# ==================== 模块二：名单结果模块 ====================
st.divider()
st.subheader("② 名单结果模块")

# ========== 编辑视图 & AI原始对照视图 ==========
draft = st.session_state.get("edit_draft_text", "")

if not draft:
    # 空状态提示（仅展示，不改变任何业务逻辑）
    st.caption("暂无名单结果：请在上方【图片提取模块】上传图片并点击【开始提取名单】。")
else:
    # ① 可折叠：只读的AI原始识别结果，方便对照
    with st.expander("🔍 AI 原始识别结果（只读，点击展开对照）", expanded=False):
        st.code(st.session_state.get("ai_original_text", ""), language="text")

    # ② 编辑视图：text_area 大文本框，允许用户自由修改
    st.text_area(
        "✏️ 可编辑名单（直接增删改，不会重新调用AI）",
        height=400,
        key="edit_draft_text"
    )

    # ========== 手动保存名单到历史（编辑不自动入库） ==========
    save_clicked = st.button(
        "✅保存名单到历史",
        disabled=st.session_state.get("saved_current", False),
        key="save_to_history_btn",
    )
    if save_clicked:
        ai_text = st.session_state.get("ai_original_text", "")
        edit_text = st.session_state.get("edit_draft_text", "")
        if not edit_text.strip():
            st.warning("名单内容为空，无法保存")
        elif not ai_text.strip():
            st.warning("本次还没有成功完成AI识别，无法保存")
        else:
            try:
                db.save_record(
                    ai_text,
                    edit_text,
                    st.session_state["source_image_png"],
                )
            except Exception as e:
                # 保存失败：不修改会话状态，保留草稿供用户重试
                st.error(f"保存失败，请重试：{e}")
            else:
                # 自动记忆本次校对差异到词库（失败不影响历史保存）
                try:
                    db.save_corrections(db.extract_corrections(ai_text, edit_text))
                except Exception:
                    pass
                st.session_state["saved_current"] = True
                st.toast("已成功保存到历史")
                st.rerun()

    # ========== TXT下载（跟随用户编辑后的草稿） ==========
    st.divider()
    export_txt = st.checkbox("✅ 是否生成TXT文档下载")
    if export_txt:
        # 下载 edit_draft_text：用户编辑后的草稿
        # st.text_area 绑定了 key="edit_draft_text"，session_state 自动同步
        download_content = st.session_state.get("edit_draft_text", "")
        txt_bytes = io.BytesIO(download_content.encode("utf-8"))
        st.download_button(
            label="📥 下载吃谷名单.txt",
            data=txt_bytes,
            file_name="吃谷名单.txt",
            mime="text/plain"
        )

# ==================== 模块三：历史记录模块 ====================
st.divider()
st.subheader("③ 历史记录模块")


def render_record_detail(record):
    """只读渲染一条历史记录：先原图，再 AI 原始文本，最后用户编辑后的名单文本"""
    image_path = record.get("image_path")
    image_file = db.PROJECT_ROOT / image_path if image_path else None
    if image_file is not None and image_file.is_file():
        st.image(
            str(image_file),
            caption="原始上传图片",
            use_container_width=True,
        )
    else:
        st.warning("原图文件不存在")
    st.markdown("AI 原始识别文本：")
    st.code(record.get("ai_original_text") or "", language="text")
    st.markdown("用户编辑后的名单文本：")
    st.code(record.get("edit_draft_text") or "", language="text")


# ========== 人名检索（只读，不改动 OCR/保存/历史逻辑） ==========
st.markdown("**🔎 人名检索**")
st.caption("按用户编辑后的名单文本模糊匹配人名，命中后展示整条历史记录")

with st.form("t07_search_form", clear_on_submit=False):
    col_input, col_btn = st.columns([4, 1])
    keyword_input = col_input.text_input(
        "输入人名关键词（支持模糊匹配）",
        placeholder="例如：小樱",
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
            st.markdown(f"**#{record['id']} ｜ 保存时间：{record['created_at']}**")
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
            st.markdown(f"**#{record['id']} ｜ 保存时间：{record['created_at']}**")
            if st.checkbox("查看这条记录", key=f"history_detail_{record['id']}"):
                image_path = record.get("image_path")
                image_file = db.PROJECT_ROOT / image_path if image_path else None
                if image_file is not None and image_file.is_file():
                    st.image(
                        str(image_file),
                        caption="原始上传图片",
                        use_container_width=True,
                    )
                else:
                    st.warning("原图文件不存在")
                st.markdown("AI 原始识别文本：")
                st.code(record.get("ai_original_text") or "", language="text")
                st.markdown("用户编辑后的名单文本：")
                st.code(record.get("edit_draft_text") or "", language="text")
            st.divider()
