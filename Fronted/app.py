import streamlit as st
import os
import json
import re
import uuid
from urllib.parse import quote_plus
from html import escape as html_escape
import time
import logging
from datetime import timezone
from typing import Iterator

# sqlite3 swap for Linux (Chroma requires SQLite >= 3.35; Ubuntu 20.04 ships 3.31)
# Must run before any 'import chromadb' anywhere in this process.
import sys as _sys_init, platform as _platform_init
if _platform_init.system() == "Linux":
    try:
        import pysqlite3 as _pysqlite3
        _sys_init.modules["sqlite3"] = _pysqlite3
    except ImportError:
        pass
del _sys_init, _platform_init
from zoneinfo import ZoneInfo
from dotenv import load_dotenv

DEMO_MODE = os.getenv("DEMO_MODE") == "1"  # 只看前台：不連 MongoDB／啟動時不載索引


def _engine_is_demo() -> bool:
    """側邊欄「LLM／Demo」切換：Demo = 不呼叫 LLM，回答與案例改用 ddgs 網路搜尋整理。

    預設：沒有 .env（DEMO_MODE）時為 Demo，否則為 LLM。
    """
    return st.session_state.get("engine", "demo" if DEMO_MODE else "llm") == "demo"
from db import init_indexes, register_user, verify_user, save_chat, list_chats, load_chat
from citation_check import check_citations, mark_invalid
from search_backend import search as search_docs, detect_city
from export_utils import build_markdown, build_html, safe_filename
from i18n import LANGUAGES, DB_MSG_KEYS, t
from intent_config import (
    ENABLE_INTENT_DETECTION,
    MAX_FOLLOWUP_ROUNDS,
    SKIP_FOLLOWUP_TRIGGERS,
    SKIP_MAX_LEN,
    MISSING_FIELDS_LABELS,
    INTENT_ANALYSIS_PROMPT,
    OVERTIME_EXTRACTION_PROMPT,
    OVERTIME_PAY_REQUIRED_FIELDS,
    FOLLOWUP_FIELDS,
)

st.set_page_config(
    page_title="勞資爭議智慧法務 AI 顧問",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="auto",
)

base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load_dotenv(os.path.join(base_dir, ".env"))

ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")

VECTOR_BACKEND = os.getenv("VECTOR_BACKEND", "chroma").lower()

EMBED_MODEL = os.getenv("EMBED_MODEL", "bge-m3").lower()
if "text2vec" in EMBED_MODEL:
    _MODEL_NAME    = "shibing624/text2vec-base-chinese"
    _MODEL_SUFFIX  = ""
else:
    _MODEL_NAME    = "BAAI/bge-m3"
    _MODEL_SUFFIX  = "_bgem3"
_LAW_COL_NAME   = f"law_chunks{_MODEL_SUFFIX}"
_CASES_COL_NAME = f"cases_chunks{_MODEL_SUFFIX}"


def _resolve_chroma_path() -> str:
    """Return writable path for ChromaDB; falls back to tempdir if preferred path fails.

    Chroma's native HNSW writer can't handle non-ASCII paths on Windows (e.g. a
    project under "新增資料夾"): it silently writes no index files, so every
    restart hits "Error loading hnsw index" and rebuilds. Such paths are
    redirected to an ASCII directory under LOCALAPPDATA.
    """
    import tempfile
    preferred = os.getenv(
        "CHROMA_DB_PATH",
        os.path.join(base_dir, "backend", "chroma_db"),
    )
    if not preferred.isascii():
        fallback = os.path.join(
            os.getenv("LOCALAPPDATA") or os.path.expanduser("~"), "law_rag", "chroma_db"
        )
        print(f"[CHROMA] 路徑含非 ASCII 字元，改用：{fallback}", flush=True)
        preferred = fallback
    try:
        os.makedirs(preferred, exist_ok=True)
        probe = os.path.join(preferred, ".write_probe")
        with open(probe, "w") as f:
            f.write("ok")
        os.remove(probe)
        return preferred
    except (OSError, PermissionError):
        tmp = os.path.join(tempfile.gettempdir(), "chroma_db")
        os.makedirs(tmp, exist_ok=True)
        return tmp


_CHROMA_DB_PATH = _resolve_chroma_path()


# ==========================================
# 1. 系統初始化
# ==========================================
init_indexes()

defaults = {
    "session_id": str(uuid.uuid4()),
    "logged_in": False,
    "username": None,
    "page": "Login",       # Login → Landing → Chat
    "user_role": None,
    "messages": [],
    "current_chat_id": None,
    "btn_input": None,
    "ui_lang": "繁體中文",
    # intent-detection state (reset when a complete RAG answer is given)
    "intent_ctx": None,    # dict with original_query/translated_query/scenario/known_info
    "followup_count": 0,   # number of follow-up rounds completed in current dialog
    "_pending_cases": None,  # list[(text, meta, score)] from last RAG query; shown on button click
    "_show_cases": False,    # whether the case panel is expanded
    "_busy_prompt": None,    # 處理中的問題（非 None 時鎖住所有輸入）
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v


def inject_css():
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Noto+Sans+TC:wght@300;400;500;700&family=Inter:wght@400;500;600&display=swap');

    /* ── 色票：ChatGPT 風格的中性色（品牌綠只留在少數強調處） ── */
    :root {
        --bg:        #ffffff;   /* 主背景 */
        --bg-soft:   #f9f9f9;   /* 側邊欄 */
        --bg-hover:  #ececec;   /* 側邊欄 hover */
        --bubble:    #f4f4f4;   /* 淺灰（按鈕 hover 等） */
        --bubble-user: #dbeafe; /* 使用者訊息泡泡（淺藍） */
        --bubble-user-text: #0b2a55;
        --border:    #e5e5e5;
        --text:      #0d0d0d;
        --text-2:    #5d5d5d;   /* 次要文字 */
        --brand:     #1a3a28;   /* 品牌墨綠（僅 logo / 重點） */
        --primary:   #0d0d0d;   /* 主要按鈕（黑） */
        --chat-w:    768px;     /* 對話欄寬 */
        /* 舊變數保留給仍引用的地方 */
        --green-800: #1a3a28; --green-700: #24512f; --green-600: #2d6a3f;
        --oat-100: #ffffff; --oat-300: #e5e5e5; --oat-600: #5d5d5d; --oat-900: #0d0d0d;
        --accent-lt: #c9a84c; --white: #ffffff;
    }

    html, body, .stApp {
        font-family: 'Noto Sans TC', 'Inter', -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif !important;
        color: var(--text);
    }
    #MainMenu, footer { visibility: hidden; }
    .stDeployButton { display: none !important; }
    .stApp { background: var(--bg) !important; }
    [data-testid="stHeader"] { background: transparent !important; }

    /* ── 主欄置中、限寬（像 ChatGPT 的對話欄） ── */
    [data-testid="stMainBlockContainer"] {
        max-width: var(--chat-w) !important;
        padding-top: 2.2rem !important;
        padding-bottom: 7rem !important;
    }
    [data-testid="stBottomBlockContainer"] {
        max-width: var(--chat-w) !important;
        padding-bottom: 1.4rem !important;
    }
    [data-testid="stBottom"] > div { background: var(--bg) !important; }

    /* ── 側邊欄：淺灰、扁平按鈕、左對齊 ── */
    [data-testid="stSidebar"] {
        background: var(--bg-soft) !important;
        border-right: 1px solid var(--border) !important;
    }
    [data-testid="stSidebar"] p, [data-testid="stSidebar"] span, [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] div, [data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3 {
        color: var(--text) !important;
    }
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"] p { color: var(--text-2) !important; }
    section[data-testid="stSidebar"] button,
    section[data-testid="stSidebar"] .stButton > button {
        background: transparent !important;
        color: var(--text) !important;
        border: none !important;
        border-radius: 10px !important;
        font-size: 0.9rem !important;
        justify-content: flex-start !important;
        text-align: left !important;
        padding: 0.45rem 0.7rem !important;
        min-height: 2.3rem !important;
        box-shadow: none !important;
        transition: background 0.15s ease;
    }
    section[data-testid="stSidebar"] button p { text-align: left !important; }
    section[data-testid="stSidebar"] button > div,
    section[data-testid="stSidebar"] button [data-testid="stMarkdownContainer"] {
        justify-content: flex-start !important; width: 100%; text-align: left !important;
    }
    section[data-testid="stSidebar"] button:hover:not(:disabled) { background: var(--bg-hover) !important; }
    section[data-testid="stSidebar"] button:focus, section[data-testid="stSidebar"] button:active {
        background: var(--bg-hover) !important; box-shadow: none !important;
    }
    section[data-testid="stSidebar"] button:disabled { opacity: 0.45; }
    /* 側邊欄第一顆按鈕（新對話）做成有框的醒目按鈕 */
    section[data-testid="stSidebar"] .st-key-new_chat_btn button {
        border: 1px solid var(--border) !important;
        background: var(--bg) !important;
        font-weight: 600 !important;
    }
    [data-testid="stSidebar"] hr { border-color: var(--border) !important; margin: 0.6rem 0 !important; }
    [data-testid="stSidebar"] [data-baseweb="select"] > div {
        background: var(--bg) !important;
        border-color: var(--border) !important;
        border-radius: 10px !important;
    }

    /* ── 標題 ── */
    h1, h2, h3, h4 { color: var(--text) !important; font-weight: 600 !important; letter-spacing: -0.2px; }

    /* ── Tabs（登入頁） ── */
    .stTabs [data-baseweb="tab-list"] { gap: 4px; border-bottom: 1px solid var(--border); background: transparent; }
    .stTabs [data-baseweb="tab"] { border-radius: 8px 8px 0 0; padding: 0.55rem 1.2rem; color: var(--text-2); }
    .stTabs [aria-selected="true"] { color: var(--text) !important; font-weight: 600; }

    /* ── 文字輸入框 ── */
    .stTextInput > div > div > input {
        border-radius: 12px !important;
        border: 1px solid var(--border) !important;
        padding: 0.6rem 1rem !important;
        background: var(--bg) !important;
        color: var(--text) !important;
    }
    .stTextInput > div > div > input:focus { border-color: #b4b4b4 !important; box-shadow: none !important; }

    /* ── 主區按鈕：圓角、細框；hover 淺灰 ── */
    [data-testid="stMain"] .stButton > button,
    [data-testid="stMain"] [data-testid="stLinkButton"] > a {
        border-radius: 999px !important;
        border: 1px solid var(--border) !important;
        background: var(--bg) !important;
        color: var(--text) !important;
        font-weight: 500 !important;
        box-shadow: none !important;
        transition: background 0.15s ease !important;
    }
    [data-testid="stMain"] .stButton > button:hover,
    [data-testid="stMain"] [data-testid="stLinkButton"] > a:hover { background: var(--bubble) !important; }

    /* ── 表單送出按鈕（主要動作：黑底白字） ── */
    [data-testid="stFormSubmitButton"] > button {
        background: var(--primary) !important;
        color: #fff !important;
        border: none !important;
        border-radius: 999px !important;
        font-weight: 600 !important;
    }
    [data-testid="stFormSubmitButton"] > button:hover { background: #2f2f2f !important; }
    [data-testid="stFormSubmitButton"] > button[kind="secondary"] {
        background: var(--bg) !important; color: var(--text) !important; border: 1px solid var(--border) !important;
    }
    [data-testid="stForm"] { border: 1px solid var(--border) !important; border-radius: 16px !important; }

    .stAlert { border-radius: 12px !important; }
    hr { border-color: var(--border) !important; margin: 0.8rem 0 !important; }

    /* ── 聊天訊息：左右對話泡泡（AI 在左、使用者在右） ── */
    [data-testid="stChatMessage"] {
        background: transparent !important;
        border: none !important;
        padding: 0.35rem 0 !important;
        gap: 0.6rem;
        align-items: flex-start;
    }
    /* AI：左側白色泡泡，左上角較尖 */
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) [data-testid="stChatMessageContent"] {
        flex: 0 1 auto !important;
        max-width: 88%;
        background: #ffffff;
        border: 1px solid var(--border);
        border-radius: 6px 20px 20px 20px;
        padding: 0.8rem 1.15rem !important;
        box-shadow: 0 1px 3px rgba(0,0,0,0.05);
    }
    /* 使用者：右側藍色泡泡，右上角較尖 */
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
        flex-direction: row-reverse;
        justify-content: flex-start;   /* row-reverse 下 flex-start 就是靠右 */
    }
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stChatMessageContent"] {
        flex: 0 1 auto !important;
        max-width: 75%;
        background: var(--bubble-user);
        border-radius: 20px 6px 20px 20px;
        padding: 0.6rem 1.1rem !important;
        margin: 0 !important;
    }
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stChatMessageContent"] p {
        margin: 0 !important; color: var(--bubble-user-text) !important;
    }
    /* Streamlit 的 Markdown 區塊預設帶 -1rem 下邊距，在泡泡內會讓高度算矮、文字被切掉 */
    [data-testid="stChatMessageContent"] [data-testid="stMarkdownContainer"] { margin-bottom: 0 !important; }
    [data-testid="stChatMessageContent"] [data-testid="stMarkdownContainer"] > :last-child { margin-bottom: 0 !important; }
    [data-testid="stChatMessageAvatarUser"] {
        background: var(--bubble-user) !important;
        border-radius: 50% !important;
        color: var(--bubble-user-text) !important;
    }
    [data-testid="stChatMessageAvatarAssistant"] {
        background: var(--bg) !important;
        border: 1px solid var(--border) !important;
        border-radius: 50% !important;
        color: var(--brand) !important;
    }
    [data-testid="stChatMessageContent"] { font-size: 1rem; line-height: 1.75; }
    /* 泡泡內的區塊（轉介、警告、狀態）不要再超出泡泡 */
    [data-testid="stChatMessageContent"] .stAlert,
    [data-testid="stChatMessageContent"] [data-testid="stExpander"] { margin-bottom: 0.4rem; }

    /* ── 聊天輸入框：膠囊形、陰影 ── */
    [data-testid="stChatInput"] {
        border-radius: 28px !important;
        border: 1px solid var(--border) !important;
        background: var(--bg) !important;
        box-shadow: 0 2px 12px rgba(0,0,0,0.06) !important;
    }
    [data-testid="stChatInput"] > div { border: none !important; background: transparent !important; }
    [data-testid="stChatInput"] textarea {
        background: transparent !important;
        border: none !important;
        color: var(--text) !important;
        font-size: 1rem !important;
    }
    [data-testid="stChatInputSubmitButton"] {
        background: var(--primary) !important;
        border-radius: 50% !important;
        color: #fff !important;
    }
    [data-testid="stChatInputSubmitButton"]:disabled { background: #d7d7d7 !important; }

    /* ── 匯出工具列 ── */
    .export-title { font-size: 0.95rem; font-weight: 600; color: var(--text);
                    white-space: nowrap; overflow: hidden; text-overflow: ellipsis; padding-top: 0.45rem; }
    [data-testid="stMain"] [data-testid="stDownloadButton"] > button {
        border-radius: 8px !important; border: 1px solid var(--border) !important; background: var(--bg) !important;
        color: var(--text-2) !important; font-size: 0.8rem !important; font-weight: 500 !important;
        padding: 0 0.65rem !important; min-height: 1.9rem !important; height: 1.9rem !important; box-shadow: none !important;
    }
    [data-testid="stMain"] [data-testid="stDownloadButton"] > button:hover { background: var(--bg-soft) !important; color: var(--text) !important; }
    [data-testid="stMain"] [data-testid="stDownloadButton"] > button p { font-size: 0.8rem !important; }

    /* ── 空白對話的歡迎畫面 ── */
    .empty-hero { text-align: center; margin: 14vh 0 1.6rem; }
    .empty-hero .logo { font-size: 2.2rem; }
    .empty-hero h1 { font-size: 1.75rem !important; margin: 0.4rem 0 0.3rem !important; }
    .empty-hero p { color: var(--text-2); font-size: 0.95rem; margin: 0; }

    /* ── 頁首（模型名稱式的小標題） ── */
    .chat-header { display: flex; align-items: baseline; gap: 0.6rem; flex-wrap: wrap; min-width: 0; }
    .chat-header .name { font-size: 1.05rem; font-weight: 600; color: var(--text); white-space: nowrap; }
    .chat-header .sub { font-size: 0.78rem; color: var(--text-2); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
    /* 頁首列：底線分隔、與對話保持距離 */
    .st-key-chat_topbar {
        border-bottom: 1px solid var(--border);
        padding-bottom: 0.55rem; margin-bottom: 1.1rem; gap: 0.4rem !important;
    }
    .st-key-chat_topbar [data-testid="stMarkdownContainer"] p { margin: 0; }

    /* ── 登入頁、身份卡片 ── */
    .login-wrapper {
        max-width: 440px; margin: 0 auto; padding: 2.5rem 2rem;
        background: var(--bg); border-radius: 16px; border: 1px solid var(--border);
    }
    .role-card {
        background: var(--bg); border-radius: 16px; padding: 1.8rem;
        border: 1px solid var(--border); transition: background 0.15s; height: 100%;
    }
    .role-card:hover { background: var(--bg-soft); }
    .role-card h3 { margin-top: 0; font-size: 1.15rem; }
    .role-card p { color: var(--text-2); font-size: 0.92rem; line-height: 1.6; margin-bottom: 1.2rem; }

    /* ── expander（案例卡片／狀態） ── */
    [data-testid="stExpander"] { background: var(--bg) !important; border: 1px solid var(--border) !important; border-radius: 12px !important; }
    [data-testid="stExpander"] summary { color: var(--text) !important; font-weight: 500; }
    [data-testid="stVerticalBlockBorderWrapper"] { border-radius: 14px !important; }
    </style>
    """, unsafe_allow_html=True)


# 對話欄寬度選項 → CSS 寬度
_CHAT_WIDTHS = {"narrow": "640px", "normal": "768px", "wide": "1000px", "full": "100%"}


def render_language_switcher():
    with st.sidebar:
        _busy = st.session_state.get("_busy_prompt") is not None
        st.selectbox("🌐 Language / 語言", list(LANGUAGES.keys()), key="ui_lang", disabled=_busy)
        st.caption(t(st.session_state.ui_lang, "hint_browser_translate"))
        if st.button("🔄 重啟介面", use_container_width=True, key="reload_ui_btn", disabled=_busy,
                     help="重新載入程式碼（含 i18n、intent_config 等模組），保留登入狀態，不重載模型與索引"):
            _reload_ui()
        # LLM／Demo 切換（放在重啟介面正下方）
        if "engine" not in st.session_state:
            st.session_state.engine = "demo" if DEMO_MODE else "llm"
        lang = st.session_state.ui_lang
        st.radio(
            t(lang, "engine_label"), ["llm", "demo"], key="engine", horizontal=True, disabled=_busy,
            format_func=lambda v: t(lang, f"engine_{v}"), help=t(lang, "engine_help"),
        )
        if st.session_state.engine == "llm" and not (ANTHROPIC_API_KEY or os.getenv("ANTHROPIC_API_KEY")):
            st.caption(t(lang, "engine_no_key"))
        # 對話欄寬度（CSS 變數 --chat-w，由 inject_css 使用）
        st.session_state.setdefault("chat_width", "normal")
        st.select_slider(
            t(lang, "width_label"), options=list(_CHAT_WIDTHS), key="chat_width",
            format_func=lambda v: t(lang, f"width_{v}"),
        )
        # 側邊欄在 DOM 中排在主 CSS 之前，需 !important 才能蓋過 inject_css 的預設值
        st.markdown(f"<style>:root{{--chat-w:{_CHAT_WIDTHS[st.session_state.chat_width]} !important;}}</style>",
                    unsafe_allow_html=True)


def _reload_ui():
    """重新載入 Fronted/ 底下的自訂模組並重跑頁面，讓修改後的程式碼立即生效。

    - app.py 本身每次 rerun 都會重新讀取，無需處理。
    - import 進來的本地模組（i18n、intent_config、referral_text…）會被快取在
      sys.modules，必須移除才會讀到新版。
    - 只清 st.cache_data；st.cache_resource（嵌入模型、向量索引）保留，避免重載太久。
    """
    import sys as _sys
    front_dir = os.path.dirname(os.path.abspath(__file__))
    for name, mod in list(_sys.modules.items()):
        f = getattr(mod, "__file__", None) or ""
        if f and os.path.dirname(os.path.abspath(f)) == front_dir and name != "__main__":
            del _sys.modules[name]
    st.cache_data.clear()
    # .streamlit/config.toml 關閉了 fileWatcher，Streamlit 會一直沿用已編譯的 app.py；
    # 清掉 script cache 才會重新讀取修改後的 app.py。
    try:
        from streamlit.runtime import Runtime
        Runtime.instance()._script_cache.clear()
    except Exception as e:  # 內部 API，版本變動時退回只重跑
        print(f"[RELOAD] 無法清除 script cache：{e}")
    st.rerun()


# ==========================================
# 3. Numpy 向量索引（@st.cache_resource 只載入一次）
# ==========================================
@st.cache_resource(show_spinner="正在載入索引...")
def _load_index():
    import json
    import time
    import numpy as np
    from sentence_transformers import SentenceTransformer

    emb_dir = os.path.join(base_dir, "backend", "embeddings")

    t0 = time.perf_counter()
    model = SentenceTransformer(_MODEL_NAME)
    load_time = time.perf_counter() - t0

    def _load(prefix):
        npy_path = os.path.join(emb_dir, f"{prefix}_embeddings{_MODEL_SUFFIX}.npy")
        if not os.path.exists(npy_path):
            raise FileNotFoundError(
                f"索引檔不存在：{npy_path}\n"
                f"請先執行：python backend/build_index.py\n"
                f"或設定 EMBED_MODEL=text2vec 使用現有索引"
            )
        emb  = np.load(npy_path)
        with open(os.path.join(emb_dir, f"{prefix}_docs{_MODEL_SUFFIX}.json"), encoding="utf-8") as f:
            data = json.load(f)
        return emb, data["texts"], data["metas"]

    law_emb,  law_texts,  law_metas  = _load("law")
    case_emb, case_texts, case_metas = _load("cases")

    dim = law_emb.shape[1]
    try:
        import psutil as _ps
        rss = _ps.Process().memory_info().rss / 1024 ** 2
        t_enc = time.perf_counter()
        model.encode(["test"], normalize_embeddings=True)
        enc_ms = (time.perf_counter() - t_enc) * 1000
        print(f"[MODEL] {_MODEL_NAME} | dim={dim} | load={load_time:.1f}s | RSS={rss:.0f}MB | encode={enc_ms:.0f}ms", flush=True)
    except ImportError:
        print(f"[MODEL] {_MODEL_NAME} | dim={dim} | load={load_time:.1f}s", flush=True)
    print(f"[INDEX] law={len(law_texts)} cases={len(case_texts)} total={len(law_texts)+len(case_texts)}", flush=True)

    return model, law_emb, law_texts, law_metas, case_emb, case_texts, case_metas


# ── ChromaDB helpers ───────────────────────────────────────────────────────

def _sanitize_meta(embed_text: str, meta: dict) -> dict:
    """Return a Chroma-compatible metadata dict (no None values)."""
    return {
        "embed_text": embed_text,
        "article_no": meta.get("article_no") or "",
        "source":     meta.get("source") or "",
        "parent_id":  meta.get("parent_id") or "",
        "chunk_idx":  int(meta.get("chunk_idx") or 0),
        "category":   meta.get("category") or "",
        "title":      meta.get("title") or "",
        "url":        meta.get("url") or "",
    }


def _build_chroma_collections(client, emb_dir, law_texts, law_metas, case_texts, case_metas):
    """Populate law_chunks + cases_chunks from existing .npy / .json. No re-encoding."""
    import numpy as np

    def _populate(prefix, col_name, texts, metas):
        npy_path = os.path.join(emb_dir, f"{prefix}_embeddings{_MODEL_SUFFIX}.npy")
        if not os.path.exists(npy_path):
            raise FileNotFoundError(
                f"索引檔不存在：{npy_path}\n"
                f"請先執行：python backend/build_index.py"
            )
        emb = np.load(npy_path)
        try:
            client.delete_collection(col_name)
        except Exception:
            pass
        col = client.create_collection(col_name, metadata={"hnsw:space": "cosine"})
        ids       = [f"{prefix}_{i}" for i in range(len(texts))]
        documents = [m.get("display_text", t) for t, m in zip(texts, metas)]
        metadatas = [_sanitize_meta(t, m) for t, m in zip(texts, metas)]
        BATCH = 1000
        for s in range(0, len(ids), BATCH):
            col.add(
                ids=ids[s:s + BATCH],
                embeddings=emb[s:s + BATCH].tolist(),
                documents=documents[s:s + BATCH],
                metadatas=metadatas[s:s + BATCH],
            )

    _populate("law",   _LAW_COL_NAME,   law_texts,  law_metas)
    _populate("cases", _CASES_COL_NAME, case_texts, case_metas)


@st.cache_resource(show_spinner="正在準備索引，首次約需 2-3 分鐘…")
def _load_chroma_index():
    """Load or build ChromaDB using local bge-m3 embeddings from JSON data files.

    Returns (model, law_col, cases_col, law_texts, law_metas,
             case_texts, case_metas) on success, or None to signal fallback.
    """
    import chromadb, json
    from sentence_transformers import SentenceTransformer

    _BGE_LAW_COL   = "law_chunks_bgem3"
    _BGE_CASES_COL = "cases_chunks_bgem3"

    def _smart_split(text, max_chars, overlap):
        if len(text) <= max_chars:
            return [text]
        chunks, start = [], 0
        while start < len(text):
            end = min(start + max_chars, len(text))
            if end < len(text):
                for b in ["。", "；", "！", "？", "\n"]:
                    pos = text.rfind(b, start + max_chars // 3, end)
                    if pos != -1:
                        end = pos + 1
                        break
            chunks.append(text[start:end])
            if end >= len(text):
                break
            start = max(start + 1, end - overlap)
        return chunks

    def _load_data():
        data_dir = os.path.join(base_dir, "backend", "data")
        def _jload(fn):
            path = os.path.join(data_dir, fn)
            return json.load(open(path, encoding="utf-8")) if os.path.exists(path) else []

        law_texts, law_metas = [], []
        for fn in ["labor_law_cleaned.json", "labor_law_rules_cleaned.json", "gender_equality_law.json"]:
            for item in _jload(fn):
                art_no    = item.get("article_no", "")
                parent_id = f"law_{art_no}"
                for idx, chunk in enumerate(_smart_split(item.get("text", ""), 500, 50)[:50]):
                    law_texts.append(chunk)
                    law_metas.append({"data_type": "law", "source": item.get("source", ""),
                                      "article_no": art_no, "parent_id": parent_id,
                                      "chunk_idx": idx, "category": "", "title": "", "url": ""})

        case_texts, case_metas = [], []
        for fn in ["taipei_cases.json", "mol_qa_cases.json", "mol_fint_cases.json",
                   "judicial_cases.json", "ntpc_cases.json", "derived_interpretations.json"]:
            for doc_idx, item in enumerate(_jload(fn)):
                content = item.get("content", "").strip()
                if not content:
                    continue
                source    = item.get("source", "")
                category  = item.get("category", "")
                label     = f"【{source} {category}】"
                parent_id = f"{fn.replace('.json', '')}_{doc_idx}"
                for idx, chunk in enumerate(_smart_split(content, 400, 50)[:50]):
                    case_texts.append(f"{label}\n{chunk}")
                    case_metas.append({"data_type": "case", "source": source, "category": category,
                                       "title": item.get("title", "").strip(), "url": item.get("url", ""),
                                       "parent_id": parent_id, "chunk_idx": idx, "article_no": ""})
        return law_texts, law_metas, case_texts, case_metas

    def _populate(client, name, texts, metas, model):
        try:
            client.delete_collection(name)
        except Exception:
            pass
        col  = client.create_collection(name, metadata={"hnsw:space": "cosine"})
        embs = model.encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False)
        ids  = [f"{name}_{i}" for i in range(len(texts))]
        for s in range(0, len(ids), 256):
            col.add(ids=ids[s:s+256], embeddings=embs[s:s+256].tolist(),
                    documents=texts[s:s+256], metadatas=metas[s:s+256])
        return col

    try:
        law_texts, law_metas, case_texts, case_metas = _load_data()

        chroma_client = chromadb.PersistentClient(path=_CHROMA_DB_PATH)
        existing = {c.name for c in chroma_client.list_collections()}

        if _BGE_LAW_COL in existing and _BGE_CASES_COL in existing:
            law_col   = chroma_client.get_collection(_BGE_LAW_COL)
            cases_col = chroma_client.get_collection(_BGE_CASES_COL)
            if law_col.count() == len(law_texts) and cases_col.count() == len(case_texts):
                model = SentenceTransformer("BAAI/bge-m3")
                print(f"[CHROMA] bge-m3 索引就緒：law={law_col.count()}, cases={cases_col.count()}", flush=True)
                return model, law_col, cases_col, law_texts, law_metas, case_texts, case_metas

        print(f"[CHROMA] 建立 bge-m3 索引（首次或資料更新後）…", flush=True)
        model     = SentenceTransformer("BAAI/bge-m3")
        law_col   = _populate(chroma_client, _BGE_LAW_COL,   law_texts,  law_metas,  model)
        cases_col = _populate(chroma_client, _BGE_CASES_COL, case_texts, case_metas, model)
        print(f"[CHROMA] 完成：law={law_col.count()}, cases={cases_col.count()}", flush=True)
        return model, law_col, cases_col, law_texts, law_metas, case_texts, case_metas

    except Exception as e:
        print(f"[CHROMA] bge-m3 索引失敗：{e}", flush=True)
        return None


def _search(model, query, embeddings, texts, metas, top_k=5, _top_k_chunks=20):
    import numpy as np
    q_emb = model.encode([query], normalize_embeddings=True)
    scores = (embeddings @ q_emb.T).flatten()
    top_idx = np.argsort(scores)[::-1][:_top_k_chunks]

    # 以 parent_id 合併：同一份文件只保留分數最高的那塊
    seen = {}
    for i in top_idx:
        pid = metas[i].get("parent_id", str(i))
        if pid not in seen or scores[i] > seen[pid][1]:
            seen[pid] = (i, float(scores[i]))

    merged = sorted(seen.values(), key=lambda x: x[1], reverse=True)[:top_k]
    return [(texts[i], metas[i], score) for i, score in merged]


def _chroma_search(model, collection, query, top_k=5, _top_k_chunks=20):
    """ChromaDB equivalent of _search(); returns [(text, meta, score)] in the same format."""
    q_emb = model.encode([query], normalize_embeddings=True)
    results = collection.query(
        query_embeddings=[q_emb[0].tolist()],
        n_results=_top_k_chunks,
        include=["documents", "metadatas", "distances"],
    )
    docs      = results["documents"][0]
    metas_raw = results["metadatas"][0]
    distances = results["distances"][0]

    # cosine distance ∈ [0, 2]; score = 1 - dist (0→identical, 1→orthogonal)
    seen = {}  # parent_id → (text, meta, score)
    for doc, raw_meta, dist in zip(docs, metas_raw, distances):
        score = 1.0 - dist
        pid   = raw_meta.get("parent_id", "")
        if pid not in seen or score > seen[pid][2]:
            meta = dict(raw_meta)
            meta["display_text"] = doc       # restore display_text stored in documents
            text = meta.pop("embed_text", doc)
            seen[pid] = (text, meta, score)

    ranked = sorted(seen.values(), key=lambda x: x[2], reverse=True)
    return ranked[:top_k]


# Force-include rules, constants, and helper functions live in force_rules.py
# so eval/test_force_rules.py can import the real implementation without
# pulling in Streamlit / Gemini / numpy.
from force_rules import (
    FORCE_ARTICLE_RULES,
    MAX_FORCED_LAW_RESULTS,
    RESTDAY_OVERTIME_FORCE_TITLES,
    _force_include_articles,
    _force_include_cases,
)
from referral_text import REFERRAL_BLOCK, REFERRAL_CONTACTS
from prompt_helpers import (
    OUT_OF_SCOPE_TEXT,
    build_system_prompt,
    build_lang_rule,
    build_missing_note,
    build_user_prompt,
    stream_reply,
)


# ==========================================
# 3b. 意圖判斷 + 情境追問輔助函式
# ==========================================
import json as _json
import re as _re

# Retry only when the stream fails before any text was shown to the user
CLAUDE_MAX_ATTEMPTS = 2
CLAUDE_MODEL = "claude-haiku-5-5"


@st.cache_resource
def _get_anthropic_client(api_key: str):
    """Shared Anthropic client — cached to avoid repeated TLS setup."""
    import anthropic as _ant
    return _ant.Anthropic(api_key=api_key)


def _claude_json_call(prompt_text: str, _label: str = "intent") -> dict | None:
    """Fire a Claude call and return parsed JSON dict, or None on any failure."""
    try:
        api_key = ANTHROPIC_API_KEY or os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            print(f"[INTENT] [{_label}] API key 未設定，略過")
            return None
        client = _get_anthropic_client(api_key)
        resp = client.messages.create(
            model=CLAUDE_MODEL,
            max_tokens=512,
            messages=[{"role": "user", "content": prompt_text}],
        )
        text = resp.content[0].text.strip()
        print(f"[INTENT] [{_label}] Claude 原始回傳: {text!r}")
        m = _re.search(r'\{.*\}', text, _re.DOTALL)
        if m:
            text = m.group()
        result = _json.loads(text)
        print(f"[INTENT] [{_label}] 解析成功")
        return result
    except Exception as _e:
        print(f"[INTENT] [{_label}] 解析失敗: {_e}")
        return None


def _analyze_intent(user_message: str, known_info: dict, ui_lang: str) -> dict | None:
    """First-pass: classify intent, detect scenario, extract known fields.

    Returns a dict with keys: translated_query, intent, scenario, known_info,
    missing_fields, follow_up. Returns None on JSON parse failure (caller falls
    back to the original RAG flow).
    """
    if _engine_is_demo():
        return _demo_analyze_intent(user_message, ui_lang)
    print(f"[INTENT] _analyze_intent 呼叫 | 問句: {user_message!r}")
    prompt = INTENT_ANALYSIS_PROMPT.format(
        user_message=user_message,
        known_info_json=_json.dumps(known_info, ensure_ascii=False),
        ui_lang=ui_lang,
    )
    result = _claude_json_call(prompt, _label="analyze_intent")
    if result:
        print(f"[INTENT]   intent       = {result.get('intent')!r}")
        print(f"[INTENT]   scenario     = {result.get('scenario')!r}")
        print(f"[INTENT]   known_info   = {result.get('known_info')}")
        print(f"[INTENT]   missing_fields = {result.get('missing_fields')}")
        print(f"[INTENT]   follow_up    = {result.get('follow_up')!r}")
    else:
        print("[INTENT] _analyze_intent: 結果為 None（解析失敗）")
    return result


def _extract_overtime_fields(user_message: str, known_info: dict, ui_lang: str) -> dict | None:
    """Mid-dialog extraction: parse field values from a follow-up answer.

    Does NOT re-classify intent. Returns a dict with is_new_question, known_info,
    missing_fields, follow_up. Returns None on failure (caller falls back).
    """
    if _engine_is_demo():  # Demo 不解析打字回答，只維持目前缺漏欄位
        missing = _missing_required(known_info)
        return {"is_new_question": False, "known_info": {}, "missing_fields": missing,
                "follow_up": t(ui_lang, "fu_more") if missing else ""}
    print(f"[INTENT] _extract_overtime_fields 呼叫 | 回覆: {user_message!r}")
    prompt = OVERTIME_EXTRACTION_PROMPT.format(
        user_message=user_message,
        known_info_json=_json.dumps(known_info, ensure_ascii=False),
        ui_lang=ui_lang,
    )
    result = _claude_json_call(prompt, _label="extract_fields")
    if result:
        print(f"[INTENT]   is_new_question = {result.get('is_new_question')}")
        print(f"[INTENT]   known_info      = {result.get('known_info')}")
        print(f"[INTENT]   missing_fields  = {result.get('missing_fields')}")
        print(f"[INTENT]   follow_up       = {result.get('follow_up')!r}")
    else:
        print("[INTENT] _extract_overtime_fields: 結果為 None（解析失敗）")
    return result


def _build_enriched_query(translated_query: str, known_info: dict) -> str:
    """Append collected field values to translated_query for a richer RAG search."""
    parts = [translated_query]
    if known_info.get("day_type"):
        parts.append(known_info["day_type"])
    if known_info.get("hours") is not None:
        parts.append(f"加班 {known_info['hours']} 小時")
    if known_info.get("wage_type") and known_info.get("wage_amount"):
        parts.append(f"{known_info['wage_type']} {known_info['wage_amount']} 元")
    elif known_info.get("wage_type"):
        parts.append(known_info["wage_type"])
    elif known_info.get("wage_amount"):
        parts.append(f"薪資 {known_info['wage_amount']} 元")
    if known_info.get("compensation_type"):
        parts.append(known_info["compensation_type"])
    return "，".join(parts)


def _missing_required(known_info: dict) -> list[str]:
    """overtime_pay 必填欄位中仍為 None 的欄位。"""
    return [f for f in OVERTIME_PAY_REQUIRED_FIELDS if known_info.get(f) in (None, "")]


# 回歸測試題（覆核書第 2 點(5)）：性別平等、勞保等非勞基法情境 → 超出範圍
_DEMO_OUT_KW = ("性別平等", "性平", "性騷擾", "勞保", "勞工保險", "sexual harassment", "gender equality")

_DEMO_OVERTIME_KW = ("加班", "overtime", "残業", "초과근무", "lembur", "làm thêm", "休息日")


def _demo_analyze_intent(user_message: str, ui_lang: str) -> dict:
    """DEMO_MODE 意圖分析假資料：含加班關鍵字 → overtime_pay 且三個必填欄位皆缺。"""
    is_ot = any(k in user_message.lower() for k in _DEMO_OVERTIME_KW)
    return {
        "translated_query": user_message,
        "intent": "solve_problem",
        "scenario": "overtime_pay" if is_ot else "other",
        "known_info": {},
        "missing_fields": list(OVERTIME_PAY_REQUIRED_FIELDS) if is_ot else [],
        "follow_up": t(ui_lang, "fu_intro") if is_ot else "",
    }


def _demo_cases(prompt: str, k: int = 3) -> list:
    """Demo 相似案例：先用 ddgs 搜勞動部／司法院網頁；失敗再從本機資料檔以字元重疊挑 k 筆。格式同後端 (text, meta, score)。"""
    try:
        from search_backend import web_search_smart
        web, _ = web_search_smart(prompt, "case", k)
        if web:
            return [(d["content"], {"ctype": "web", "title": d["title"], "source": d["source"],
                                    "url": d["url"], "display_text": d["content"]}, None) for d in web]
    except Exception as e:
        print(f"[DEMO] 相似案例網路搜尋失敗，改用本機：{e!r}", flush=True)
    grams = {prompt[i:i + 2] for i in range(len(prompt) - 1)}
    scored = []
    for fn in ("mol_qa_cases", "judicial_cases", "mol_fint_cases"):
        for i, d in enumerate(_load_case_file(fn)):
            txt = (d.get("title", "") + d.get("content", ""))[:600]
            hit = sum(1 for g in grams if g in txt)
            if hit:
                scored.append((hit, fn, i, d))
    scored.sort(key=lambda x: -x[0])
    top = scored[:k]
    best = top[0][0] if top else 1
    return [
        (d.get("content", "")[:400],
         {"parent_id": f"{fn}_{i}", "source": d.get("source", ""), "category": d.get("category", ""),
          "title": d.get("title", ""), "url": d.get("url", "")},
         round(0.5 + 0.4 * hit / best, 2))
        for hit, fn, i, d in top
    ]


def _web_answer_text(prompt: str) -> str | None:
    """Demo 模式回答：用 ddgs 網路搜尋（政府網站）＋本機法條比對整理成固定版面；失敗回傳 None。"""
    try:
        from search_backend import web_search_smart
        web, used_q = web_search_smart(prompt, "all", 5)   # 口語問句先改寫成法律關鍵字
    except Exception as e:  # 沒裝 ddgs、沒網路、被限流
        print(f"[DEMO] 網路搜尋失敗：{e!r}", flush=True)
        return None
    # 法條依據：先取網頁摘要中提到、且資料庫有收錄的條文（例：勞動基準法第 17 條），不足再用本機比對補
    import search_backend as _sb
    law_index = {(d["source"], d["article"]): d for d in _sb._docs()[0]}
    laws, seen = [], set()
    cited = check_citations(" ".join(d.get("content", "") for d in web)).get("valid", [])
    for c in cited:
        d = law_index.get((c["law"], c["article"]))
        if d and (c["law"], c["article"]) not in seen:
            seen.add((c["law"], c["article"]))
            laws.append(d)
        if len(laws) >= 4:
            break
    if len(laws) < 3:
        laws += [d for d in search_docs(used_q, "law", 3) if (d["source"], d["article"]) not in seen][: 3 - len(laws)]
    lines = ["### 結論與做法", t(st.session_state.ui_lang, "demo_web_intro"),
             "", f"_{t(st.session_state.ui_lang, 'demo_search_terms')}：{used_q}_", ""]
    if web:
        for d in web:
            snippet = (d.get("content") or "").replace("\n", " ")[:160]
            lines.append(f"- [{d['title']}]({d['url']})（{d['source']}）：{snippet}")
    else:
        lines.append(t(st.session_state.ui_lang, "search_no_results"))
    lines += ["", "### 法條依據"]
    if laws:
        for d in laws:
            first = (d.get("content") or "").split("。")[0][:80]
            lines.append(f"- {d['title']}：{first}。")
    else:
        lines.append("- " + t(st.session_state.ui_lang, "search_no_results"))
    return "\n".join(lines)


def _demo_answer(prompt: str) -> Iterator[str]:
    """DEMO_MODE 假回答：模擬串流輸出與固定版面，不呼叫任何後端。"""
    import time as _t
    if "#empty" in prompt:          # 測試：模型沒有輸出任何內容
        return
    if "#cite" in prompt:           # 測試：引用驗證（一條編造、一條資料庫外）
        prompt = prompt + "（另見勞動基準法第 999 條、勞工保險條例第 20 條）"
    if "#error" in prompt:          # 測試：輸出一半後連線中斷
        for ch in "### 結論與做法\n（測試模式）這段回答會在中途中斷…":
            yield ch
            _t.sleep(0.01)
        raise ConnectionError("DEMO 模擬中斷")
    text = (
        "### 結論與做法\n"
        f"（測試模式假回答）您詢問的是：「{prompt}」。"
        "此處會顯示 AI 生成的結論與建議做法。\n\n"
        "### 法條依據\n"
        "- 勞動基準法第 24 條（示意）\n"
        "- 勞動基準法第 32 條（示意）"
    )
    if "#out" in prompt or any(k in prompt for k in _DEMO_OUT_KW):  # 測試：超出範圍
        text = OUT_OF_SCOPE_TEXT
    elif not any(f in prompt for f in ("#cite", "#slow")):  # 一般問題：改用 ddgs 網路搜尋整理
        text = _web_answer_text(prompt) or (text + "\n\n" + t(st.session_state.ui_lang, "demo_web_fallback"))
    delay = 0.05 if "#slow" in prompt else 0.005   # 測試：#slow 放慢串流，方便看鎖定狀態
    if "#slow" in prompt:
        _t.sleep(2)                                  # 模擬檢索耗時
    for ch in text:
        yield ch
        _t.sleep(delay)


def _handle_prompt(prompt: str, persona: str, lang: str) -> str | Iterator[str]:
    """Route a user prompt through intent detection + optional follow-up + RAG.

    Falls back to query_rag_system() directly whenever intent detection is
    disabled, JSON parsing fails, or the scenario is not overtime_pay.
    """
    print(f"[INTENT] ── _handle_prompt ──────────────────────────────")
    print(f"[INTENT] ENABLE_INTENT_DETECTION = {ENABLE_INTENT_DETECTION}")
    print(f"[INTENT] 使用者問句: {prompt!r}")

    def _is_skip(text: str) -> bool:
        return (
            len(text) <= SKIP_MAX_LEN
            and any(kw in text for kw in SKIP_FOLLOWUP_TRIGGERS)
        )

    def _new_question(qprompt: str) -> str:
        """Handle a fresh (non-mid-dialog) question."""
        analysis = _analyze_intent(qprompt, {}, lang)
        if (
            analysis
            and analysis.get("intent") == "solve_problem"
            and analysis.get("scenario") == "overtime_pay"
            and analysis.get("missing_fields")
            and not _is_skip(qprompt)
        ):
            print(f"[INTENT] 分支: 追問 | follow_up={analysis.get('follow_up')!r}")
            st.session_state.intent_ctx = {
                "original_query":   qprompt,
                "translated_query": analysis.get("translated_query") or qprompt,
                "scenario":         "overtime_pay",
                "known_info":       analysis.get("known_info") or {},
                "missing":          list(analysis.get("missing_fields") or []),
            }
            st.session_state.followup_count = 0
            return analysis.get("follow_up") or ""
        else:
            reason = "解析失敗" if not analysis else f"intent={analysis.get('intent')!r} scenario={analysis.get('scenario')!r}"
            print(f"[INTENT] 分支: 直接 RAG | {reason}")
            sq = analysis.get("translated_query") if analysis else None
            return query_rag_system(qprompt, persona, lang, search_query_override=sq)

    if not (ENABLE_INTENT_DETECTION or _engine_is_demo()):
        print("[INTENT] 未執行: 功能關閉 (ENABLE_INTENT_DETECTION=False) → 直接 RAG")
        return query_rag_system(prompt, persona, lang)

    ctx = st.session_state.intent_ctx
    print(f"[INTENT] intent_ctx = {'有進行中對話' if ctx else '無 (新問題)'}")

    if ctx is not None:
        # ── Mid-dialog: processing a follow-up answer ─────────────────────
        # 前端按鈕表單：「跳過」或結構化答案（不需再呼叫 LLM 解析）
        form_skip   = st.session_state.pop("_followup_skip", False)
        form_answer = st.session_state.pop("_followup_answer", None)
        if form_skip or _is_skip(prompt):
            print(f"[INTENT] 分支: mid-dialog 跳過 → 直接 RAG (原問句)")
            st.session_state.intent_ctx = None
            st.session_state.followup_count = 0
            return query_rag_system(
                ctx["original_query"], persona, lang,
                search_query_override=ctx["translated_query"],
            )

        if form_answer is not None:
            merged = {**ctx["known_info"], **{k: v for k, v in form_answer.items() if v not in (None, "")}}
            missing_now = _missing_required(merged)
            result = {
                "is_new_question": False,
                "known_info": form_answer,
                "missing_fields": missing_now,
                "follow_up": t(lang, "fu_more") if missing_now else "",
            }
        else:
            result = _extract_overtime_fields(prompt, ctx["known_info"], lang)
        if result is None:
            # JSON failure → fallback with what we have
            print("[INTENT] 分支: extraction 解析失敗 → fallback RAG (原問句)")
            st.session_state.intent_ctx = None
            st.session_state.followup_count = 0
            return query_rag_system(
                ctx["original_query"], persona, lang,
                search_query_override=ctx["translated_query"],
            )

        if result.get("is_new_question"):
            print("[INTENT] 分支: is_new_question=True → 清空 ctx，重新分析新問題")
            st.session_state.intent_ctx = None
            st.session_state.followup_count = 0
            return _new_question(prompt)

        # Merge new non-null values into known_info
        for k, v in (result.get("known_info") or {}).items():
            if v is not None:
                ctx["known_info"][k] = v
        st.session_state.followup_count += 1
        missing = result.get("missing_fields") or []

        if missing and st.session_state.followup_count < MAX_FOLLOWUP_ROUNDS:
            print(f"[INTENT] 分支: 繼續追問 (round={st.session_state.followup_count}) | missing={missing}")
            ctx["missing"] = list(missing)
            return result.get("follow_up") or ""

        # Reached limit or all fields collected → proceed to RAG
        enriched = _build_enriched_query(ctx["translated_query"], ctx["known_info"])
        print(f"[INTENT] 分支: 追問完成 → RAG | enriched={enriched!r} | missing={missing or None}")
        st.session_state.intent_ctx = None
        st.session_state.followup_count = 0
        return query_rag_system(
            enriched, persona, lang,
            search_query_override=enriched,
            missing_fields=missing or None,
        )

    else:
        return _new_question(prompt)


# ==========================================
# 4. 後端 RAG 引擎 (Gemini + Numpy 搜尋)
# ==========================================
_rag_logger = logging.getLogger("rag_timing")
if not _rag_logger.handlers:
    _rag_log_path = os.path.join(base_dir, "rag_timing.log")
    _rag_handler = logging.FileHandler(_rag_log_path, encoding="utf-8")
    _rag_handler.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
    _rag_logger.addHandler(_rag_handler)
    _rag_logger.setLevel(logging.INFO)


def query_rag_system(
    user_prompt: str,
    system_prompt: str,
    ui_lang: str,
    *,
    search_query_override: str | None = None,
    missing_fields: list[str] | None = None,
) -> str | Iterator[str]:
    """Run retrieval eagerly, then return a generator that streams the answer.

    Returns a plain string for early errors (missing API key, retrieval failure).

    search_query_override: pre-translated Chinese query from _analyze_intent;
        if provided, the internal translation call is skipped.
    missing_fields: list of required field names that were not collected;
        if non-empty, a disclaimer is appended to final_prompt asking Gemini
        NOT to assume values.
    """
    if _engine_is_demo():
        st.session_state["_pending_cases"] = _demo_cases(user_prompt)
        st.session_state["_show_cases"] = False
        return _demo_answer(user_prompt)
    try:
        api_key = ANTHROPIC_API_KEY or os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            return t(ui_lang, "err_no_api_key")

        _t0 = time.perf_counter()
        client = _get_anthropic_client(api_key)

        _use_chroma = VECTOR_BACKEND == "chroma"
        if _use_chroma:
            _chroma_res = _load_chroma_index()
            if _chroma_res is None:
                _use_chroma = False  # fallback: chroma failed both times
            else:
                model, law_col, cases_col, law_texts, law_metas, case_texts, case_metas = _chroma_res
        if not _use_chroma:
            model, law_emb, law_texts, law_metas, case_emb, case_texts, case_metas = _load_index()
        _t_load = time.perf_counter()

        def _is_chinese(text: str) -> bool:
            chinese_chars = sum(1 for c in text if "一" <= c <= "鿿")
            return chinese_chars / max(len(text), 1) >= 0.3

        if search_query_override is not None:
            # Translation already done by _analyze_intent — skip the extra call
            search_query = search_query_override
        else:
            search_query = user_prompt
            if not _is_chinese(user_prompt):
                try:
                    search_query = client.messages.create(
                        model=CLAUDE_MODEL,
                        max_tokens=256,
                        messages=[{"role": "user", "content": f"請將以下使用者問題翻譯成繁體中文，只需要輸出翻譯結果，不要加任何說明：\n\n{user_prompt}"}],
                    ).content[0].text.strip()
                except Exception:
                    search_query = user_prompt
        _t_trans = time.perf_counter()

        if _use_chroma:
            l_results = _chroma_search(model, law_col, search_query, top_k=5)
        else:
            l_results = _search(model, search_query, law_emb, law_texts, law_metas, top_k=5)
        _t_law_search = time.perf_counter()

        fired_mutex: set = set()
        for rule in FORCE_ARTICLE_RULES:
            if rule["mutex"] and rule["mutex"] in fired_mutex:
                continue
            if any(k in search_query for k in rule["keywords"]):
                l_results = _force_include_articles(
                    search_query, l_results, law_texts, law_metas,
                    rule["keywords"], rule["articles"]
                )
                if rule["mutex"]:
                    fired_mutex.add(rule["mutex"])
        l_results = l_results[:MAX_FORCED_LAW_RESULTS]
        _t_force_l = time.perf_counter()

        if _use_chroma:
            c_results = _chroma_search(model, cases_col, search_query, top_k=5)
        else:
            c_results = _search(model, search_query, case_emb, case_texts, case_metas, top_k=5)
        _t_case_search = time.perf_counter()

        _overtime_kw = next(r["keywords"] for r in FORCE_ARTICLE_RULES if r["name"] == "加班延長工時")
        c_results = _force_include_cases(
            search_query, c_results, case_texts, case_metas, _overtime_kw, RESTDAY_OVERTIME_FORCE_TITLES
        )
        _t_force_c = time.perf_counter()

        law_ctx = ""
        for d, m, _ in l_results:
            display = m.get("display_text", d)
            law_ctx += f"【法規內容】：{display}\n【條號】：{m.get('source', '')} {m.get('article_no', '')}\n\n"

        # c_results are saved to session_state for the "查看相似案例" button;
        # they are NOT included in the Gemini prompt (saves tokens).
        st.session_state["_pending_cases"] = c_results
        st.session_state["_show_cases"]    = False

        # 回答語言邏輯：永遠跟著 UI 語言選項走。
        lang_rule = build_lang_rule(ui_lang, LANGUAGES.get(ui_lang, "Traditional Chinese"))

        # Missing-fields disclaimer — only appended when fields were still absent
        # after the follow-up dialog, so Gemini won't invent numbers.
        labels = "、".join(MISSING_FIELDS_LABELS.get(f, f) for f in (missing_fields or []))
        missing_note = build_missing_note(labels)

        final_prompt = build_user_prompt(law_ctx, user_prompt, lang_rule, missing_note)
        _t_prompt = time.perf_counter()

    except Exception as e:
        return f"🚨 異常：{str(e)}"

    _stats = {"t_first": None, "usage": None, "retries": 0}

    def _raw() -> Iterator[str]:
        """Yield raw Claude text chunks, recording first-token time and usage.

        Retries a failed/timed-out request only if no text was yielded yet;
        once the user has seen part of the answer, the error is re-raised.
        """
        for attempt in range(1, CLAUDE_MAX_ATTEMPTS + 1):
            emitted = False
            try:
                with client.messages.stream(
                    model=CLAUDE_MODEL,
                    max_tokens=2048,
                    system=system_prompt,
                    messages=[{"role": "user", "content": final_prompt}],
                ) as stream:
                    for text_chunk in stream.text_stream:
                        if text_chunk:
                            if _stats["t_first"] is None:
                                _stats["t_first"] = time.perf_counter()
                            emitted = True
                            yield text_chunk
                    final_msg = stream.get_final_message()
                    if final_msg:
                        _stats["usage"] = final_msg.usage
                return
            except Exception as e:
                if emitted or attempt == CLAUDE_MAX_ATTEMPTS:
                    raise
                _stats["retries"] += 1
                print(f"[CLAUDE] 第 {attempt} 次呼叫失敗，重試：{e}", flush=True)

    def _stream() -> Iterator[str]:
        """Stream the <answer> body; OUT scope gets the fixed referral text instead."""
        is_out = False
        try:
            for piece in stream_reply(_raw()):
                # stream_reply yields the OUT_OF_SCOPE_TEXT object itself for OUT scope
                is_out = is_out or piece is OUT_OF_SCOPE_TEXT
                yield piece
        except Exception as e:
            _rag_logger.info(
                f"q={user_prompt[:25]!r} ERROR after {time.perf_counter()-_t_prompt:.3f}s "
                f"retries={_stats['retries']} shown={_stats['t_first'] is not None} err={e!r}"
            )
            raise  # 由前端 _stream_safely() 顯示多語錯誤訊息與「重新產生」按鈕

        _t_claude = time.perf_counter()
        _t_first  = _stats["t_first"]
        _usage    = _stats["usage"]

        # Token usage (Anthropic SDK: usage.input_tokens / output_tokens)
        _input_tok  = int(getattr(_usage, "input_tokens",  0) or 0)
        _output_tok = int(getattr(_usage, "output_tokens", 0) or 0)

        _rag_logger.info(
            f"q={user_prompt[:25]!r} zh={_is_chinese(user_prompt)} "
            f"load={_t_load-_t0:.3f}s "
            f"trans={_t_trans-_t_load:.3f}s "
            f"law_search={_t_law_search-_t_trans:.3f}s "
            f"force_l={_t_force_l-_t_law_search:.3f}s "
            f"case_search={_t_case_search-_t_force_l:.3f}s "
            f"force_c={_t_force_c-_t_case_search:.3f}s "
            f"prompt={_t_prompt-_t_force_c:.3f}s "
            f"ttft={(_t_first or _t_claude)-_t_prompt:.3f}s "
            f"claude={_t_claude-_t_prompt:.3f}s "
            f"total={_t_claude-_t0:.3f}s "
            f"prompt_chars={len(final_prompt)} "
            f"input_tok={_input_tok} output_tok={_output_tok} "
            f"scope={'OUT' if is_out else 'IN'} retries={_stats['retries']}"
        )

        # 轉介與免責改由前端 _render_answer() 固定顯示（多語），不再附在串流內容後面

    return _stream()


# ==========================================
# 4. 頁面一：登入 / 註冊
# ==========================================
def show_login_page():
    render_language_switcher()
    lang = st.session_state.ui_lang

    st.markdown("<br><br>", unsafe_allow_html=True)
    _, mid, _ = st.columns([1, 1.6, 1])
    with mid:
        st.markdown(
            "<div style='"
            "background:#faf8f4;"
            "border:1px solid #e6dece;"
            "border-radius:16px;"
            "padding:2.4rem 2.2rem 2rem;"
            "box-shadow:0 4px 24px rgba(15,35,24,0.09);"
            "'>"
            "<div style='text-align:center; margin-bottom:0.8rem;'>"
            "<span style='font-size:2.6rem; line-height:1;'>⚖️</span>"
            "</div>"
            f"<h2 style='text-align:center; color:#1a3a28; font-size:1.4rem;"
            f" font-weight:700; margin-bottom:0.25rem; letter-spacing:-0.2px;'>"
            f"{t(lang, 'app_title').replace('⚖️ ', '')}</h2>"
            f"<p style='text-align:center; color:#7a6e58; margin-bottom:1.6rem;"
            f" font-size:0.9rem;'>{t(lang, 'login_subheader')}</p>",
            unsafe_allow_html=True,
        )

        tab_login, tab_register = st.tabs([t(lang, "tab_login"), t(lang, "tab_register")])

        with tab_login:
            with st.form("login_form"):
                username = st.text_input(t(lang, "field_username"))
                password = st.text_input(t(lang, "field_password"), type="password")
                if st.form_submit_button(t(lang, "btn_login"), use_container_width=True):
                    if not username or not password:
                        st.error(t(lang, "err_empty_credentials"))
                    else:
                        ok, result = verify_user(username.strip(), password)
                        if ok:
                            st.session_state.logged_in = True
                            st.session_state.username  = result
                            st.session_state.page      = "Landing"
                            st.rerun()
                        else:
                            st.error(t(lang, DB_MSG_KEYS.get(result, result)))

        with tab_register:
            with st.form("register_form"):
                new_user  = st.text_input(t(lang, "field_username"), key="reg_user")
                new_pass  = st.text_input(t(lang, "field_password_hint"), type="password")
                new_pass2 = st.text_input(t(lang, "field_password_confirm"), type="password")
                if st.form_submit_button(t(lang, "btn_register"), use_container_width=True):
                    if not new_user or not new_pass:
                        st.error(t(lang, "err_empty_credentials"))
                    elif len(new_pass) < 6:
                        st.error(t(lang, "err_password_too_short"))
                    elif new_pass != new_pass2:
                        st.error(t(lang, "err_password_mismatch"))
                    else:
                        ok, msg = register_user(new_user.strip(), new_pass)
                        localized_msg = t(lang, DB_MSG_KEYS.get(msg, msg))
                        if ok:
                            st.success(localized_msg + t(lang, "msg_register_success_suffix"))
                        else:
                            st.error(localized_msg)

        st.markdown("</div>", unsafe_allow_html=True)


# ==========================================
# 5. 頁面二：身份選擇 (Landing Page)
# ==========================================
def show_landing_page():
    render_language_switcher()
    lang = st.session_state.ui_lang

    # ── Hero ──────────────────────────────────────────────────────────────────
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown(
        "<div style='text-align:center; padding:0.5rem 0 1.8rem;'>"
        "<div style='display:inline-block; background:#1a3a28; border-radius:50%;"
        " width:64px; height:64px; line-height:64px; font-size:2rem; margin-bottom:1rem;'>⚖️</div>"
        "<h1 style='color:#1a3a28; font-size:1.9rem; font-weight:700; margin-bottom:0.35rem;'>"
        + t(lang, "app_title").replace("⚖️ ", "") +
        "</h1>"
        f"<p style='color:#2d6a3f; font-size:1.05rem; font-weight:500; margin-bottom:0.3rem;'>"
        f"{t(lang, 'landing_subheader')}</p>"
        f"<p style='color:#7a6e58; font-size:0.9rem;'>{t(lang, 'landing_desc')}</p>"
        "</div>",
        unsafe_allow_html=True,
    )

    # ── 角色卡 ────────────────────────────────────────────────────────────────
    _, c1, _, c2, _ = st.columns([0.8, 3, 0.4, 3, 0.8])

    with c1:
        st.markdown(
            "<div class='role-card'>"
            "<div style='font-size:2rem; margin-bottom:0.7rem;'>🙋</div>"
            "<h3 style='color:#1a3a28; font-size:1.15rem; margin-bottom:0.5rem;'>"
            + t(lang, "role_label_employee") +
            "</h3>"
            f"<p style='color:#7a6e58; font-size:0.9rem; line-height:1.65; margin-bottom:1.2rem;'>"
            f"{t(lang, 'role_employee_desc')}</p>"
            "<div style='height:3px; background:linear-gradient(90deg,#2d6a3f,#c9a84c);"
            " border-radius:2px; margin-bottom:0.8rem;'></div>"
            "</div>",
            unsafe_allow_html=True,
        )
        if st.button(t(lang, "role_employee_btn"), use_container_width=True, key="emp_btn"):
            st.session_state.user_role        = "Employee"
            st.session_state.page             = "Chat"
            st.session_state.messages         = []
            st.session_state.current_chat_id  = None
            st.rerun()

    with c2:
        st.markdown(
            "<div class='role-card'>"
            "<div style='font-size:2rem; margin-bottom:0.7rem;'>🏢</div>"
            "<h3 style='color:#1a3a28; font-size:1.15rem; margin-bottom:0.5rem;'>"
            + t(lang, "role_label_employer") +
            "</h3>"
            f"<p style='color:#7a6e58; font-size:0.9rem; line-height:1.65; margin-bottom:1.2rem;'>"
            f"{t(lang, 'role_employer_desc')}</p>"
            "<div style='height:3px; background:linear-gradient(90deg,#2d6a3f,#c9a84c);"
            " border-radius:2px; margin-bottom:0.8rem;'></div>"
            "</div>",
            unsafe_allow_html=True,
        )
        if st.button(t(lang, "role_employer_btn"), use_container_width=True, key="er_btn"):
            st.session_state.user_role        = "Employer"
            st.session_state.page             = "Chat"
            st.session_state.messages         = []
            st.session_state.current_chat_id  = None
            st.rerun()

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown(
        f"<p style='text-align:center; color:#7a6e58; font-size:0.85rem;'>"
        f"{t(lang, 'landing_caption').format(username=st.session_state.username)}</p>",
        unsafe_allow_html=True,
    )


def _stream_safely(resp, lang: str) -> tuple[str, bool]:
    """顯示回答（字串或串流），回傳 (完整內容, 是否出錯)。

    - 串流中途出錯：保留已顯示的部分，接著顯示多語錯誤訊息。
    - 串流沒有任何內容：顯示「沒有產生回答」。
    """
    if isinstance(resp, str):
        st.markdown(resp)
        return resp, False

    state = {"err": None, "n": 0}

    def _guard():
        try:
            for piece in resp:
                if piece:
                    state["n"] += 1
                    yield piece
        except Exception as e:  # noqa: BLE001 — 任何錯誤都要讓使用者看到訊息而非白畫面
            print(f"[STREAM] 中斷：{e!r}", flush=True)
            state["err"] = e

    out = st.write_stream(_guard())
    text = out if isinstance(out, str) else "".join(map(str, out or []))
    if state["err"] is not None:
        msg = t(lang, "err_stream_interrupted").format(err=type(state["err"]).__name__)
        st.error(msg)
        return (text + "\n\n" if text else "") + "🚨 " + msg, True
    if state["n"] == 0:
        msg = t(lang, "err_empty_answer")
        st.warning(msg)
        return "⚠️ " + msg, True
    return text, False


_HEADING = re.compile(r"(?m)^\s*#{2,4}\s+.*$")
_ARTICLE = re.compile(
    r"((?:[\u4e00-\u9fff]{2,12}?(?:法|條例|細則))?\s*第\s*[0-9０-９一二三四五六七八九十百零〇\-－、，,及和與\s]+條(?:\s*之\s*[0-9一二三四五六七八九十]+)?(?:\s*⚠️)?)"
)


def _split_answer(text: str) -> tuple[str, str] | None:
    """把模型回答拆成（結論與做法, 法條依據）。標題可能已被翻譯，所以只看「第 1、2 個 ### 標題」。"""
    heads = list(_HEADING.finditer(text))
    if len(heads) < 2:
        return None
    conclusion = text[heads[0].end():heads[1].start()].strip()
    basis = text[heads[1].end():].strip()
    return conclusion, basis


def _bold_articles(basis: str) -> str:
    """法條依據每一行的第一個「法規＋條號」加粗（已加粗的行不動）。"""
    out = []
    for line in basis.splitlines():
        if "**" not in line:
            line = _ARTICLE.sub(lambda m: f"**{m.group(1).strip()}**", line, count=1)
        out.append(line)
    return "\n".join(out)


def _referral_list(out_of_scope: bool, city: str | None) -> list[dict]:
    """要顯示的轉介：out_only 只在超出範圍時出現；city_only 只在問句提到該城市時出現；提到的城市排最前面。"""
    items = [c for c in REFERRAL_CONTACTS
             if not (c.get("out_only") and not out_of_scope)
             and not (c.get("city_only") and c["id"] != city)]
    return sorted(items, key=lambda c: 0 if c["id"] == city else 1)


def _render_referral(lang: str, out_of_scope: bool = False, city: str | None = None) -> None:
    lines = [f"**{t(lang, 'ref_title')}**"]
    for c in _referral_list(out_of_scope, city):
        pin = "📍 " if c["id"] == city else ""
        bits = [f"**{pin}{t(lang, 'ref_' + c['id'] + '_name')}**"]
        if c["phone"]:
            bits.append(f"📞 [{c['phone']}](tel:{c['phone']})")
        if c["url"]:
            bits.append(f"🌐 [{t(lang, 'ref_website')}]({c['url']})")
        lines.append("- " + "　".join(bits))
    st.info("\n".join(lines))


def _render_answer(msg: dict, lang: str) -> None:
    """固定回答版面：結論與做法 → 法條依據 → 轉介 → 免責聲明。超出範圍只顯示轉介。"""
    if msg.get("scope") == "OUT":
        st.markdown(f"#### {t(lang, 'sec_out_of_scope')}")
        st.markdown(t(lang, "out_of_scope_msg"))
        _render_referral(lang, out_of_scope=True, city=msg.get("city"))
        st.caption(t(lang, "disclaimer"))
        return
    parts = _split_answer(msg["content"])
    if parts is None:  # 模型沒照格式：原樣顯示，仍附轉介與免責
        st.markdown(msg["content"])
    else:
        conclusion, basis = parts
        st.markdown(f"#### {t(lang, 'sec_conclusion')}")
        st.markdown(conclusion)
        st.markdown(f"#### {t(lang, 'sec_legal_basis')}")
        st.markdown(_bold_articles(basis))
    _render_citation_warning(msg.get("citations"), lang)
    _render_referral(lang, city=msg.get("city"))
    st.caption(t(lang, "disclaimer"))


def _render_citation_warning(citations: dict | None, lang: str) -> None:
    """引用驗證結果：資料庫找不到的條號（可能編造）用 warning，不在資料庫範圍的法規用 info。"""
    if not citations:
        return
    invalid = citations.get("invalid") or []
    unverifiable = citations.get("unverifiable") or []
    if invalid:
        items = "\n".join(f"- ⚠️ {c['text']}" for c in invalid)
        st.warning(f"{t(lang, 'cite_warn_invalid')}\n\n{items}")
    if unverifiable:
        items = "\n".join(f"- {c['text']}" for c in unverifiable)
        st.info(f"{t(lang, 'cite_warn_unverifiable')}\n\n{items}")


def _export_extras(msg: dict, lang: str) -> str:
    """匯出時附在回答後面的內容：引用驗證提醒、轉介、免責（與畫面一致，使用目前語言）。"""
    if msg.get("error") or not msg.get("scope"):
        return ""
    out = []
    cit = msg.get("citations") or {}
    if cit.get("invalid"):
        out += [f"> {t(lang, 'cite_warn_invalid').strip('*')}"] + [f"> - ⚠️ {c['text']}" for c in cit["invalid"]]
    if cit.get("unverifiable"):
        out += [f"> {t(lang, 'cite_warn_unverifiable')}"] + [f"> - {c['text']}" for c in cit["unverifiable"]]
    out.append(f"**{t(lang, 'ref_title')}**")
    for c in _referral_list(msg.get("scope") == "OUT", msg.get("city")):
        bits = [t(lang, "ref_" + c["id"] + "_name")]
        if c["phone"]:
            bits.append(f"📞 {c['phone']}")
        if c["url"]:
            bits.append(f"[{t(lang, 'ref_website')}]({c['url']})")
        out.append("- " + "　".join(bits))
    out += ["", f"_{t(lang, 'disclaimer')}_"]
    return "\n".join(out)


def _render_export_toolbar(lang: str) -> None:
    msgs = st.session_state.messages
    first_q = next((m["content"] for m in msgs if m["role"] == "user"), "chat")
    title = first_q.strip().replace("\n", " ")[:30]
    labels = {"user": t(lang, "export_user"), "assistant": t(lang, "export_assistant"),
              "exported_at": t(lang, "export_time")}
    md = build_markdown(title, msgs, labels, lambda m: _export_extras(m, lang))

    # 由呼叫端的水平容器排在頁首右側；按鈕寬度依文字（不拉伸）
    st.download_button(t(lang, "export_md"), md, file_name=safe_filename(title, "md"),
                       mime="text/markdown", width="content", key="dl_md", help=t(lang, "export_md_help"))
    st.download_button(t(lang, "export_html"), build_html(title, md), file_name=safe_filename(title, "html"),
                       mime="text/html", width="content", key="dl_html", help=t(lang, "export_html_help"))
    st.download_button(t(lang, "export_pdf"), build_html(title, md, auto_print=True),
                       file_name=safe_filename(title, "print.html"), mime="text/html",
                       width="content", key="dl_pdf", help=t(lang, "export_pdf_help"))


def _render_followup_form(lang: str) -> None:
    """情境補問：依 FOLLOWUP_FIELDS 產生按鈕／數字欄位，送出或跳過後交給 _handle_prompt。"""
    ctx = st.session_state.intent_ctx
    missing = [f for f in (ctx.get("missing") or _missing_required(ctx["known_info"]))
               if f in FOLLOWUP_FIELDS]
    if not missing:
        return
    round_no = st.session_state.followup_count + 1
    answer: dict = {}
    with st.form(key=f"followup_form_{round_no}", border=True):
        st.markdown(f"**{t(lang, 'fu_title')}**")
        st.caption(t(lang, "fu_round").format(n=round_no, max=MAX_FOLLOWUP_ROUNDS))
        for field in missing:
            cfg = FOLLOWUP_FIELDS[field]
            label = t(lang, f"fu_field_{field}")
            if cfg["type"] == "choice":
                answer[field] = st.radio(
                    label, cfg["options"], index=None, horizontal=True,
                    format_func=lambda v: t(lang, f"fu_opt_{v}"), key=f"fu_{field}_{round_no}",
                )
            elif cfg["type"] == "number":
                answer[field] = st.number_input(
                    label, min_value=cfg["min"], max_value=cfg["max"], step=cfg["step"],
                    value=None, placeholder=t(lang, "fu_ph_hours"), key=f"fu_{field}_{round_no}",
                )
            elif cfg["type"] == "wage":
                c1, c2 = st.columns([1, 2])
                with c1:
                    answer["wage_type"] = st.radio(
                        t(lang, "fu_field_wage_type"), cfg["wage_type_options"], index=0,
                        format_func=lambda v: t(lang, f"fu_opt_{v}"), key=f"fu_wage_type_{round_no}",
                    )
                with c2:
                    answer[field] = st.number_input(
                        label, min_value=cfg["min"], step=cfg["step"], value=None,
                        placeholder=t(lang, "fu_ph_wage"), key=f"fu_{field}_{round_no}",
                    )
        b1, b2 = st.columns(2)
        submitted = b1.form_submit_button(t(lang, "fu_btn_submit"), type="primary", use_container_width=True)
        skipped   = b2.form_submit_button(t(lang, "fu_btn_skip"), use_container_width=True)

    if skipped:
        st.session_state["_followup_skip"] = True
        st.session_state.btn_input = t(lang, "fu_msg_skipped")
        st.rerun()
    if submitted:
        filled = {k: v for k, v in answer.items() if v not in (None, "") and k != "wage_type"}
        if not filled:
            st.warning(t(lang, "fu_err_empty"))
            return
        if answer.get("wage_amount") is None:
            answer.pop("wage_type", None)  # 沒填金額時不送薪資類型
        for k in ("hours", "wage_amount"):  # 4.0 → 4，避免查詢字串出現小數點
            if isinstance(answer.get(k), float) and answer[k].is_integer():
                answer[k] = int(answer[k])
        # 使用者訊息以目前介面語言呈現
        parts = []
        if answer.get("day_type"):
            parts.append(t(lang, f"fu_opt_{answer['day_type']}"))
        if answer.get("hours") is not None:
            parts.append(t(lang, "fu_fmt_hours").format(h=f"{answer['hours']:g}"))
        if answer.get("wage_amount") is not None:
            parts.append(t(lang, "fu_fmt_wage").format(
                wt=t(lang, f"fu_opt_{answer['wage_type']}"), amt=f"{answer['wage_amount']:,.0f}"))
        st.session_state["_followup_answer"] = {k: v for k, v in answer.items() if v is not None}
        st.session_state.btn_input = " · ".join(parts)
        st.rerun()


# parent_id 前綴 → 案例類型（i18n key：case_type_<type>）
_CASE_TYPE_BY_FILE = {
    "judicial_cases": "judgment",
    "mol_fint_cases": "interpretation",
    "derived_interpretations": "interpretation",
    "mol_qa_cases": "qa",
    "taipei_cases": "local",
    "ntpc_cases": "local",
}


@st.cache_data(show_spinner=False)
def _load_case_file(fn: str) -> list:
    path = os.path.join(base_dir, "backend", "data", f"{fn}.json")
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _case_full(meta: dict) -> dict:
    """用 parent_id（<檔名>_<索引>）回查原始文件，取得全文與日期；查不到回傳空 dict。"""
    pid = meta.get("parent_id") or ""
    fn, _, idx = pid.rpartition("_")
    if not fn or not idx.isdigit():
        return {}
    docs = _load_case_file(fn)
    i = int(idx)
    return docs[i] if 0 <= i < len(docs) else {}


def _render_case_results(c_results: list, lang: str) -> None:
    """相似案例卡片：類型標籤、標題（案號）、來源／日期、相似度、150 字摘要、全文、原文連結。

    只讀 st.session_state["_pending_cases"]，不重新查詢、不呼叫 LLM。
    """
    st.markdown("---")
    head_l, head_r = st.columns([4, 1])
    head_l.markdown(t(lang, "similar_cases_title"))
    if head_r.button(t(lang, "btn_hide_cases"), key="hide_cases_btn", use_container_width=True):
        st.session_state["_show_cases"] = False
        st.rerun()
    if not c_results:
        st.info(t(lang, "no_similar_cases"))
        return
    for n, (text, meta, score) in enumerate(c_results):
        full = _case_full(meta)
        pid_file = (meta.get("parent_id") or "").rpartition("_")[0]
        ctype = meta.get("ctype") or _CASE_TYPE_BY_FILE.get(pid_file, "other")
        title = meta.get("title") or full.get("title") or f"{meta.get('source', '')} {meta.get('category', '')}".strip()
        source = meta.get("source") or full.get("source") or ""
        category = meta.get("category") or full.get("category") or ""
        date = full.get("date") or ""
        url = meta.get("url") or full.get("url") or ""
        body = (full.get("content") or meta.get("display_text") or text or "").strip()
        summary = body[:150] + ("…" if len(body) > 150 else "")

        with st.expander(f"{t(lang, 'case_type_' + ctype)}｜{title}", expanded=(n == 0)):
            info = [f"**{t(lang, 'label_source')}**：{source}" + (f"（{category}）" if category else "")]
            if date:
                info.append(f"**{t(lang, 'label_date')}**：{date}")
            if isinstance(score, (int, float)):
                info.append(f"**{t(lang, 'label_similarity')}**：{score:.2f}")
            st.markdown("　·　".join(info))
            st.markdown(f"> {summary}")
            if len(body) > 150 and st.toggle(t(lang, "btn_show_full_text"), key=f"case_full_{n}"):
                with st.container(height=300):
                    st.markdown(body)
            if url:
                st.markdown(f"[{t(lang, 'link_view_source')}]({url})")


# ==========================================
# 6. 頁面三：AI 聊天室 (Chat Room)
# ==========================================
def show_chat_room():
    render_language_switcher()
    lang = st.session_state.ui_lang
    # 處理中：第一輪記下問題後 rerun，第二輪在輸入元件都 disabled 的狀態下產生回答
    _busy = st.session_state.get("_busy_prompt") is not None

    persona = build_system_prompt(st.session_state.user_role)
    if st.session_state.user_role == "Employee":
        title   = t(lang, "chat_title_employee")
        btns = [
            (t(lang, "qe_btn1"), t(lang, "qe_q1")),
            (t(lang, "qe_btn2"), t(lang, "qe_q2")),
            (t(lang, "qe_btn3"), t(lang, "qe_q3")),
            (t(lang, "qe_btn4"), t(lang, "qe_q4")),
        ]
    else:
        title   = t(lang, "chat_title_employer")
        btns = [
            (t(lang, "qr_btn1"), t(lang, "qr_q1")),
            (t(lang, "qr_btn2"), t(lang, "qr_q2")),
            (t(lang, "qr_btn3"), t(lang, "qr_q3")),
            (t(lang, "qr_btn4"), t(lang, "qr_q4")),
        ]

    role_label = t(lang, "role_label_employee" if st.session_state.user_role == "Employee" else "role_label_employer")

    # --- 側邊欄 ---
    with st.sidebar:
        # Brand header
        st.markdown(
            "<div style='padding:0.6rem 0 0.2rem; text-align:center;'>"
            "<span style='font-size:1.6rem;'>⚖️</span>"
            f"<p style='color:#d4e8da; font-size:0.78rem; margin:0.3rem 0 0;"
            f" letter-spacing:0.5px; opacity:0.75;'>{t(lang, 'sidebar_title')}</p>"
            "</div>",
            unsafe_allow_html=True,
        )
        st.divider()

        # Account info
        st.markdown(
            f"<p style='color:#a8c8b0; font-size:0.8rem; margin-bottom:0.15rem;'>"
            f"👤 {st.session_state.username}</p>"
            f"<p style='color:#c9a84c; font-size:0.78rem; margin-bottom:0.8rem;"
            f" font-weight:500;'>[ {role_label} ]</p>",
            unsafe_allow_html=True,
        )

        if st.button(t(lang, "btn_new_chat"), use_container_width=True, disabled=_busy, key="new_chat_btn"):
            st.session_state.messages        = []
            st.session_state.current_chat_id = None
            st.session_state["_pending_cases"] = None
            st.session_state.intent_ctx = None
            st.session_state.followup_count = 0
            st.session_state["_show_cases"]    = False
            st.rerun()

        if st.button(t(lang, "btn_open_search"), use_container_width=True, key="open_search_btn", disabled=_busy):
            st.session_state.page = "Search"
            st.rerun()

        if st.button(t(lang, "btn_switch_role"), use_container_width=True, disabled=_busy):
            st.session_state.page            = "Landing"
            st.session_state.messages        = []
            st.session_state.current_chat_id = None
            st.session_state["_pending_cases"] = None
            st.session_state.intent_ctx = None
            st.session_state.followup_count = 0
            st.session_state["_show_cases"]    = False
            st.rerun()

        if st.button(t(lang, "btn_logout"), use_container_width=True, disabled=_busy):
            for k in ["logged_in", "username", "user_role", "messages", "current_chat_id"]:
                st.session_state[k] = defaults[k]
            st.session_state["_pending_cases"] = None
            st.session_state.intent_ctx = None
            st.session_state.followup_count = 0
            st.session_state["_show_cases"]    = False
            st.session_state.page = "Login"
            st.rerun()

        st.divider()

        # Quick questions
        st.markdown(
            f"<p style='color:#a8c8b0; font-size:0.78rem; font-weight:600;"
            f" letter-spacing:0.4px; text-transform:uppercase; margin-bottom:0.5rem;'>"
            f"{t(lang, 'quick_questions_title')}</p>",
            unsafe_allow_html=True,
        )
        for label, value in btns:
            if st.button(label, use_container_width=True, disabled=_busy):
                st.session_state.btn_input = value

        st.divider()

        # Chat history
        st.markdown(
            f"<p style='color:#a8c8b0; font-size:0.78rem; font-weight:600;"
            f" letter-spacing:0.4px; text-transform:uppercase; margin-bottom:0.5rem;'>"
            f"{t(lang, 'history_title')}</p>",
            unsafe_allow_html=True,
        )
        saved_chats = list_chats(st.session_state.username)
        if not saved_chats:
            st.info(t(lang, "history_empty"))
        else:
            for chat in saved_chats:
                cid = chat["chat_id"]
                updated_at = chat["updated_at"].replace(tzinfo=timezone.utc)
                local_time = updated_at.astimezone(ZoneInfo("Asia/Taipei"))
                time_str = local_time.strftime("%m/%d %H:%M")
                label = chat.get("title") or time_str
                if st.button(label, key=cid, help=time_str, use_container_width=True, disabled=_busy):
                    st.session_state.messages        = load_chat(st.session_state.username, cid)
                    st.session_state.current_chat_id = cid
                    st.rerun()

    # --- 主聊天區：頁首一列（左：名稱＋說明；右：匯出按鈕，有對話時才出現） ---
    with st.container(horizontal=True, vertical_alignment="center", key="chat_topbar"):
        st.markdown(
            f"<div class='chat-header'><span class='name'>⚖️ {title}</span>"
            f"<span class='sub'>{t(lang, 'chat_subtitle')}</span></div>",
            unsafe_allow_html=True, width="stretch",
        )
        if st.session_state.messages and not _busy:
            _render_export_toolbar(lang)

    # 空白對話：ChatGPT 式的置中歡迎語＋建議問題
    if not st.session_state.messages and not _busy:
        st.markdown(
            f"<div class='empty-hero'><div class='logo'>⚖️</div>"
            f"<h1>{t(lang, 'empty_greeting')}</h1><p>{t(lang, 'empty_hint')}</p></div>",
            unsafe_allow_html=True,
        )
        cols = st.columns(2)
        for i, (label, value) in enumerate(btns):
            if cols[i % 2].button(f"{label}", key=f"suggest_{i}", use_container_width=True):
                st.session_state.btn_input = value
                st.rerun()

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            if msg["role"] == "assistant" and msg.get("scope"):
                _render_answer(msg, lang)  # 內含引用驗證提醒
            else:
                st.markdown(msg["content"])
                _render_citation_warning(msg.get("citations"), lang)

    # ── 回答失敗時提供「重新產生」──
    _last = st.session_state.messages[-1] if st.session_state.messages else None
    if _last and _last.get("role") == "assistant" and _last.get("error") and _last.get("retry_prompt"):
        if st.button(t(lang, "btn_retry"), key="retry_btn"):
            st.session_state.btn_input = _last["retry_prompt"]
            st.rerun()

    # ── 「查看相似案例」按鈕（出現在最後一則 AI 回答之後）──
    _has_cases = bool(st.session_state.get("_pending_cases"))
    _last_is_assistant = (
        bool(st.session_state.messages)
        and st.session_state.messages[-1]["role"] == "assistant"
    )
    _last_is_out = _last_is_assistant and st.session_state.messages[-1].get("scope") == "OUT"
    if _has_cases and _last_is_assistant and not _last_is_out:  # 超出範圍不提供相似案例
        if not st.session_state.get("_show_cases"):
            if st.button(t(lang, "btn_show_cases")):
                st.session_state["_show_cases"] = True
                st.rerun()
        else:
            _render_case_results(st.session_state["_pending_cases"], lang)

    if st.session_state.get("intent_ctx") is not None and _last_is_assistant:
        _render_followup_form(lang)

    prompt = st.chat_input(
        t(lang, "chat_input_busy") if _busy else t(lang, "chat_input_placeholder"), disabled=_busy
    )
    if st.session_state.btn_input:
        prompt = st.session_state.btn_input
        st.session_state.btn_input = None

    # 輸入檢查：空白一律擋；少於 2 字也擋，但補問中允許單字回答（如時數「4」）
    if prompt is not None and not _busy:
        prompt = prompt.strip()
        _in_followup = st.session_state.get("intent_ctx") is not None
        if not prompt or (len(prompt) < 2 and not _in_followup):
            st.toast(t(lang, "err_input_too_short"), icon="⚠️")
            prompt = None

    # 第一輪：記下問題、顯示在對話中，立刻 rerun 讓所有輸入元件變成 disabled
    if prompt and not _busy:
        st.session_state["_pending_cases"] = None
        st.session_state["_show_cases"]    = False
        st.session_state.messages.append({"role": "user", "content": prompt})
        st.session_state["_busy_prompt"] = prompt
        st.rerun()

    # 第二輪：產生回答（此時輸入框、按鈕都鎖住）
    if _busy:
        prompt = st.session_state["_busy_prompt"]
        # 不用 try/finally：若產生途中被 rerun 打斷，_busy_prompt 仍保留，下一輪會接著回答，
        # 不會留下沒有回答的問題。_answer_prompt 內部已處理所有錯誤。
        _answer_prompt(prompt, persona, lang)
        st.session_state["_busy_prompt"] = None
        st.rerun()


def _answer_prompt(prompt: str, persona: str, lang: str) -> None:
    """顯示處理階段、串流回答，存成一則 assistant 訊息並寫入歷史紀錄。"""
    with st.chat_message("assistant"):
        status = st.status(t(lang, "stage_retrieving"), expanded=False)
        try:
            # 不用 with status:——離開 with 會自動標成完成；這裡要等串流結束才標
            status.write(t(lang, "stage_retrieving_detail"))
            resp = _handle_prompt(prompt, persona, lang)
            status.update(label=t(lang, "stage_generating"), state="running")
            resp, failed = _stream_safely(resp, lang)
            # 早期錯誤（例如缺 API key）以「🚨」開頭的字串回傳：視為失敗，不套回答版面
            if isinstance(resp, str) and resp.lstrip().startswith("🚨"):
                failed = True
            status.update(label=t(lang, "stage_error" if failed else "stage_done"),
                          state="error" if failed else "complete")
        except Exception as e:  # 檢索／前置分析失敗，尚未開始串流
            print(f"[STREAM] 回答前失敗：{e!r}", flush=True)
            status.update(label=t(lang, "stage_error"), state="error")
            msg = t(lang, "err_stream_interrupted").format(err=type(e).__name__)
            st.error(msg)
            resp, failed = "🚨 " + msg, True
    citations, scope = None, None
    # 補問中（intent_ctx 仍存在）回傳的是追問句，不是正式回答：不套固定版面、不做引用驗證
    is_followup_question = st.session_state.get("intent_ctx") is not None
    if not failed and isinstance(resp, str) and not is_followup_question:
        scope = "OUT" if resp.strip().startswith(OUT_OF_SCOPE_TEXT[:12]) else "IN"
        citations = check_citations(resp) if scope == "IN" else None
        if citations:
            resp = mark_invalid(resp, citations)
    st.session_state.messages.append(
        {"role": "assistant", "content": resp, "error": failed,
         "retry_prompt": prompt if failed else None, "citations": citations, "scope": scope,
         "city": detect_city(prompt)}
    )

    if not st.session_state.current_chat_id:
        st.session_state.current_chat_id = str(uuid.uuid4())

    save_chat(st.session_state.username, st.session_state.current_chat_id, st.session_state.messages)


# ==========================================
# 6-2. 頁面四：法條與案例查詢（覆核書第三節 C1～C6）
# ==========================================
_SEARCH_SCOPES = ["all", "law", "case"]
_SEARCH_SOURCES = ["local", "backend", "web"]
# (i18n key, Google site: 限定網域；None = 一般搜尋)
_WEB_SEARCH = [("google", None), ("moj", "law.moj.gov.tw"), ("mol", "mol.gov.tw"), ("judicial", "judicial.gov.tw")]


def _backend_search(query: str, scope: str, k: int) -> list[dict]:
    """用聊天用的正式檢索（Chroma 向量庫，失敗退回 NumPy）查詢，轉成 search_backend 的 dict 格式。

    索引無法載入時 raise，由呼叫端退回本機關鍵字搜尋。（DEMO_MODE 啟動時沒預載，第一次會較慢。）
    """
    res = _load_chroma_index() if VECTOR_BACKEND == "chroma" else None
    if res is not None:
        model, law_col, cases_col, *_ = res
        run = lambda col: _chroma_search(model, col, query, top_k=k)  # noqa: E731
        law_hits = run(law_col) if scope in ("all", "law") else []
        case_hits = run(cases_col) if scope in ("all", "case") else []
    else:
        model, law_emb, law_texts, law_metas, case_emb, case_texts, case_metas = _load_index()
        law_hits = _search(model, query, law_emb, law_texts, law_metas, top_k=k) if scope in ("all", "law") else []
        case_hits = _search(model, query, case_emb, case_texts, case_metas, top_k=k) if scope in ("all", "case") else []

    import search_backend as _sb
    out = []
    for text, meta, score in law_hits:
        src = meta.get("source", "")
        art = _sb._norm_art(meta.get("article_no", ""))
        url_tpl = _sb._LAW_URL.get(src)
        out.append({"kind": "law", "ctype": "law", "title": f"{src} 第 {art} 條", "article": art,
                    "source": src, "date": "", "url": url_tpl.format(n=art) if url_tpl else "",
                    "content": meta.get("display_text", text), "score": float(score), "exact": False})
    for text, meta, score in case_hits:
        full = _case_full(meta)
        pid_file = (meta.get("parent_id") or "").rpartition("_")[0]
        out.append({"kind": "case", "ctype": _CASE_TYPE_BY_FILE.get(pid_file, "other"),
                    "title": meta.get("title") or full.get("title", ""), "article": "",
                    "source": meta.get("source") or full.get("source", ""), "date": full.get("date", ""),
                    "url": meta.get("url") or full.get("url", ""),
                    "content": full.get("content") or meta.get("display_text", text),
                    "score": float(score), "exact": False})
    # C2：條號精準命中排最前（沿用 search_backend 的規則）
    exact = _sb._exact_articles(query, _sb._docs()[0]) if scope in ("all", "law") else []
    keys = {(d["source"], d["article"]) for d in exact}
    out = [d for d in out if (d["source"], d["article"]) not in keys]
    out.sort(key=lambda d: -d["score"])
    return (exact + out)[:k]


def show_search_page():
    render_language_switcher()
    lang = st.session_state.ui_lang

    with st.sidebar:
        st.divider()
        if st.button(t(lang, "btn_back_to_chat"), use_container_width=True, key="back_chat_btn"):
            st.session_state.page = "Chat" if st.session_state.user_role else "Landing"
            st.rerun()

    st.markdown(
        f"<div style='border-bottom:2px solid #e6dece; padding-bottom:0.6rem; margin-bottom:0.8rem;'>"
        f"<h2 style='color:#1a3a28; font-size:1.35rem; font-weight:700; margin:0;'>"
        f"{t(lang, 'search_title')}</h2>"
        f"<span style='color:#7a6e58; font-size:0.85rem;'>{t(lang, 'search_subtitle')}</span>"
        f"</div>",
        unsafe_allow_html=True,
    )

    # C1：搜尋區（用 form，按 Enter 也能送出）
    with st.form("search_form", border=True):
        query = st.text_input(
            t(lang, "search_input_label"),
            value=st.session_state.get("_search_query", ""),
            placeholder=t(lang, "search_placeholder"),
        )
        c1, c2 = st.columns([3, 2])
        with c1:
            scope = st.radio(
                t(lang, "search_scope_label"), _SEARCH_SCOPES, horizontal=True,
                index=_SEARCH_SCOPES.index(st.session_state.get("_search_scope", "all")),
                format_func=lambda v: t(lang, f"search_scope_{v}"),
            )
        with c2:
            k = st.slider(t(lang, "search_k_label"), min_value=5, max_value=10,
                          value=st.session_state.get("_search_k", 5))
        source = st.radio(
            t(lang, "search_source_label"), _SEARCH_SOURCES, horizontal=True,
            index=_SEARCH_SOURCES.index(st.session_state.get(
                "_search_source", "web" if _engine_is_demo() else "backend")),
            format_func=lambda v: t(lang, f"search_source_{v}"),
            help=t(lang, "search_source_help"),
        )
        submitted = st.form_submit_button(t(lang, "btn_search"), type="primary", use_container_width=True)

    if submitted:
        q = (query or "").strip()
        if not q:
            st.toast(t(lang, "err_input_too_short"), icon="⚠️")
        else:
            st.session_state["_search_query"] = q
            st.session_state["_search_scope"] = scope
            st.session_state["_search_k"] = k
            st.session_state["_search_source"] = source
            used = source
            with st.spinner(t(lang, "thinking_spinner")):
                if source == "web":
                    try:
                        from search_backend import web_search
                        results = web_search(q, scope, k)
                    except Exception as e:  # 沒裝 ddgs、沒網路或被限流 → 退回本機
                        print(f"[SEARCH] 網路搜尋失敗，改用本機：{e!r}", flush=True)
                        st.warning(t(lang, "search_web_unavailable").format(err=type(e).__name__))
                        results, used = search_docs(q, scope, k), "local"
                elif source == "backend":
                    try:
                        results = _backend_search(q, scope, k)
                    except Exception as e:  # DEMO_MODE、索引未載入或檢索失敗 → 退回本機
                        print(f"[SEARCH] 後端檢索不可用，改用本機：{e!r}", flush=True)
                        st.warning(t(lang, "search_backend_unavailable"))
                        results, used = search_docs(q, scope, k), "local"
                else:
                    results = search_docs(q, scope, k)
            st.session_state["_search_results"] = results
            st.session_state["_search_used"] = used

    # 免費的瀏覽器搜尋：只把查詢字串帶到外部網站，在新分頁開啟（不呼叫任何 API）
    q_now = st.session_state.get("_search_query", "")
    if q_now:
        st.caption(t(lang, "search_web_label"))
        cols = st.columns(len(_WEB_SEARCH))
        for col, (key, site) in zip(cols, _WEB_SEARCH):
            terms = f"{q_now} site:{site}" if site else f"{q_now} 勞動基準法"
            col.link_button(t(lang, f"search_web_{key}"),
                            "https://www.google.com/search?q=" + quote_plus(terms),
                            use_container_width=True)

    results = st.session_state.get("_search_results")
    if results is not None:
        used = st.session_state.get("_search_used", "local")
        st.caption(t(lang, "search_used_source").format(src=t(lang, f"search_source_{used}")))
        _render_search_results(results, lang)


def _render_search_results(results: list, lang: str) -> None:
    """C6 搜尋結果卡片：類別標籤、條號／標題、精準命中、來源、日期、相似度、150 字摘要、全文、原文連結。"""
    st.caption(t(lang, "search_result_count").format(n=len(results)))
    if not results:
        st.info(f"{t(lang, 'search_no_results')}\n\n{t(lang, 'search_no_results_tip')}")
        return
    for n, d in enumerate(results):
        body = (d.get("content") or "").strip()
        summary = body[:150] + ("…" if len(body) > 150 else "")
        badge = t(lang, "case_type_" + d.get("ctype", "other"))
        exact = f"　🎯 **{t(lang, 'search_exact_hit')}**" if d.get("exact") else ""
        with st.container(border=True):
            st.markdown(f"{badge}　**{d.get('title', '')}**{exact}")
            info = [f"{t(lang, 'label_source')}：{d.get('source', '')}"]
            if d.get("date"):
                info.append(f"{t(lang, 'label_date')}：{d['date']}")
            if isinstance(d.get("score"), (int, float)) and not d.get("exact"):
                info.append(f"{t(lang, 'label_similarity')}：{d['score']:.2f}")
            st.caption("　·　".join(info))
            st.markdown(summary)
            if len(body) > 150:
                with st.expander(t(lang, "btn_show_full_text")):
                    st.markdown(body)
            if d.get("url"):
                st.markdown(f"[{t(lang, 'link_view_source')}]({d['url']})")


# ==========================================
# 7. 主程式 — 頁面路由
# ==========================================

# Pre-load index at startup so the spinner shows immediately instead of on first query.
# @st.cache_resource ensures this runs only once per process lifetime.
if DEMO_MODE:
    pass
elif VECTOR_BACKEND == "chroma":
    if _load_chroma_index() is None:
        st.warning("⚠️ Chroma 索引載入失敗（已嘗試重建），已自動退回 NumPy 路徑。詳情請查看終端機日誌。")
        _load_index()
else:
    _load_index()

inject_css()

if not st.session_state.logged_in:
    show_login_page()
elif st.session_state.page == "Landing":
    show_landing_page()
elif st.session_state.page == "Search":
    show_search_page()
else:
    show_chat_room()
