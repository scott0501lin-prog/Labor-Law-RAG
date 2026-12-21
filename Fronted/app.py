import streamlit as st
import os
import re
import uuid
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

DEMO_MODE = os.getenv("DEMO_MODE") == "1"  # 只看前台：不連 MongoDB／啟動時不載索引（start.bat 沒有 .env 時設定）


def _engine_is_demo() -> bool:
    """側邊欄「LLM／Demo」切換：Demo = 不呼叫 LLM，回答與案例改用 ddgs 網路搜尋整理。

    預設：DEMO_MODE（沒有 .env）時為 Demo，否則為 LLM。
    """
    return st.session_state.get("engine", "demo" if DEMO_MODE else "llm") == "demo"


from db import init_indexes, register_user, verify_user, save_chat, list_chats, load_chat
from search_backend import detect_city
from export_utils import build_markdown, build_html, safe_filename
from i18n import LANGUAGES, DB_MSG_KEYS, t
from intent_config import (
    ENABLE_INTENT_DETECTION,
    MAX_FOLLOWUP_ROUNDS,
    SKIP_FOLLOWUP_TRIGGERS,
    SKIP_MAX_LEN,
    MAX_CLARIFY_QUESTIONS,
    INTENT_ANALYSIS_PROMPT,
)

st.set_page_config(
    page_title="勞資爭議智慧法務 AI 顧問",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="auto",
)

base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load_dotenv(os.path.join(base_dir, ".env"))

def _clean_secret(name: str) -> str | None:
    """Env secret with stray whitespace / quotes removed.

    Pasting a key into a hosting dashboard often adds a trailing newline or
    the quotes from .env; httpx then rejects the header and the SDK reports
    it as APIConnectionError, which looks like a network problem.
    """
    raw = os.getenv(name)
    if raw is None:
        return None
    val = raw.strip().strip('"').strip("'").strip()
    # Warn on a suspicious shape (never log the value). Not on every rerun:
    # Streamlit re-executes this module on each interaction.
    if val != raw or not val.startswith("sk-ant-"):
        print(f"[CONFIG] {name}: len={len(val)} prefix_ok={val.startswith('sk-ant-')} "
              f"cleaned={val != raw}", flush=True)
    return val or None


ANTHROPIC_API_KEY = _clean_secret("ANTHROPIC_API_KEY")

VECTOR_BACKEND = os.getenv("VECTOR_BACKEND", "chroma").lower()

# BM25 (jieba) + vector fused by RRF; set HYBRID_SEARCH=0 for vector-only.
HYBRID_SEARCH = os.getenv("HYBRID_SEARCH", "1") != "0"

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
    "_busy_prompt": None,    # 處理中的問題（非 None 時鎖住所有輸入）
    "ui_lang": "繁體中文",
    # intent-detection state (reset when a complete RAG answer is given)
    "intent_ctx": None,    # pending clarification: query/rounds/questions/analysis
    "_pending_cases": None,  # list[(text, meta, score)] from last RAG query; shown on button click
    "_show_cases": False,    # whether the case panel is expanded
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
        # 開發工具：只在 Demo 模式或 DEV_TOOLS=1 時顯示，正式網站不出現
        if DEMO_MODE or os.getenv("DEV_TOOLS") == "1":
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
@st.cache_resource(show_spinner="正在載入模型與索引…")
def _load_artifacts():
    """Model + precomputed vectors from backend/build_index.py (loaded once).

    Nothing is encoded at startup: vectors are built offline, so a cold
    start only loads the model and two .npy files.
    Returns dict(model, law/cases → (emb float32, texts, metas, version)).
    """
    import json
    import numpy as np
    from sentence_transformers import SentenceTransformer

    emb_dir = os.path.join(base_dir, "backend", "embeddings")

    def _load(prefix):
        npy_path = os.path.join(emb_dir, f"{prefix}_embeddings{_MODEL_SUFFIX}.npy")
        doc_path = os.path.join(emb_dir, f"{prefix}_docs{_MODEL_SUFFIX}.json")
        if not (os.path.exists(npy_path) and os.path.exists(doc_path)):
            raise FileNotFoundError(f"索引檔不存在：{npy_path}\n請先執行：python backend/build_index.py")
        emb = np.load(npy_path).astype(np.float32)   # stored as float16
        with open(doc_path, encoding="utf-8") as f:
            data = json.load(f)
        if len(emb) != len(data["texts"]):
            raise ValueError(f"{prefix}: 向量數 {len(emb)} 與文字數 {len(data['texts'])} 不符，請重跑 build_index.py")
        return emb, data["texts"], data["metas"], data.get("corpus_version", str(len(emb)))

    t0 = time.perf_counter()
    model = SentenceTransformer(_MODEL_NAME)
    load_time = time.perf_counter() - t0
    out = {"model": model, "law": _load("law"), "cases": _load("cases")}
    print(f"[MODEL] {_MODEL_NAME} load={load_time:.1f}s | "
          f"[INDEX] law={len(out['law'][1])} cases={len(out['cases'][1])}", flush=True)
    return out


@st.cache_resource(show_spinner="正在載入索引...")
def _load_index():
    a = _load_artifacts()
    (law_emb, law_texts, law_metas, _), (case_emb, case_texts, case_metas, _) = a["law"], a["cases"]
    return a["model"], law_emb, law_texts, law_metas, case_emb, case_texts, case_metas


# ── ChromaDB helpers ───────────────────────────────────────────────────────

def _sanitize_meta(embed_text: str, meta: dict) -> dict:
    """Chroma metadata accepts only str/int/float/bool: drop None, join lists.
    display_text is stored as the Chroma document instead."""
    out = {"embed_text": embed_text}
    for k, v in meta.items():
        if k == "display_text" or v is None:
            continue
        if isinstance(v, (list, tuple)):
            v = "、".join(map(str, v))
        out[k] = v if isinstance(v, (str, int, float, bool)) else str(v)
    return out


def _populate_collection(client, name, emb, texts, metas, version):
    """(Re)create a collection from precomputed vectors — no encoding."""
    try:
        client.delete_collection(name)
    except Exception:
        pass
    col = client.create_collection(name, metadata={"hnsw:space": "cosine", "corpus_version": version})
    documents = [m.get("display_text", t) for t, m in zip(texts, metas)]
    metadatas = [_sanitize_meta(t, m) for t, m in zip(texts, metas)]
    for s in range(0, len(texts), 1000):
        col.add(ids=[f"{name}_{i}" for i in range(s, min(s + 1000, len(texts)))],
                embeddings=emb[s:s + 1000].tolist(),
                documents=documents[s:s + 1000], metadatas=metadatas[s:s + 1000])
    return col


@st.cache_resource(show_spinner="正在準備索引…")
def _load_chroma_index():
    """Chroma collections filled from the precomputed vectors.

    Rebuilt only when missing or when corpus_version (content hash written by
    build_index.py) changed; that takes seconds since nothing is re-encoded.
    Returns (model, law_col, cases_col, law_texts, law_metas, case_texts,
    case_metas), or None to signal the NumPy fallback.
    """
    try:
        import chromadb
        a = _load_artifacts()
        client = chromadb.PersistentClient(path=_CHROMA_DB_PATH)
        cols = {}
        for kind, name in (("law", _LAW_COL_NAME), ("cases", _CASES_COL_NAME)):
            emb, texts, metas, version = a[kind]
            try:
                col = client.get_collection(name)
                fresh = (col.metadata or {}).get("corpus_version") == version and col.count() == len(texts)
            except Exception:
                col, fresh = None, False
            if not fresh:
                t0 = time.perf_counter()
                col = _populate_collection(client, name, emb, texts, metas, version)
                print(f"[CHROMA] {name}: 由預算向量重建 {col.count()} 筆，{time.perf_counter() - t0:.1f}s", flush=True)
            cols[kind] = col
        law, cases = a["law"], a["cases"]
        print(f"[CHROMA] 索引就緒：law={cols['law'].count()}, cases={cols['cases'].count()}", flush=True)
        return a["model"], cols["law"], cols["cases"], law[1], law[2], cases[1], cases[2]
    except Exception as e:
        print(f"[CHROMA] 索引失敗，改用 NumPy：{e}", flush=True)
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


@st.cache_resource(show_spinner="正在建立關鍵字索引…")
def _load_bm25(kind: str, backend: str, _texts: list, _metas: list):
    """BM25 index per corpus. kind/backend form the cache key; the
    underscore-prefixed lists are skipped by Streamlit's hasher."""
    from hybrid_search import BM25Index
    t0 = time.perf_counter()
    idx = BM25Index(_texts, _metas)
    print(f"[BM25] {kind}/{backend}: {len(_texts)} chunks in {time.perf_counter() - t0:.1f}s", flush=True)
    return idx


@st.cache_resource
def _penalty_index(backend: str, _texts: list, _metas: list):
    """(article → penalty articles map, (law, article) → (text, meta) of chunk 0)."""
    pmap = build_penalty_map(_texts, _metas)
    first = {}
    for t, m in zip(_texts, _metas):
        first.setdefault((m.get("source"), m.get("article_no")), (t, m))
    print(f"[PENALTY] {backend}: {len(pmap)} articles mapped to penalty provisions", flush=True)
    return pmap, first


@st.cache_resource
def _article_db(backend: str, _texts: list, _metas: list) -> dict:
    """{(law, article_no): full article text} for the citation check."""
    _, first = _penalty_index(backend, _texts, _metas)
    return {k: (m.get("display_text") or t) for k, (t, m) in first.items()}


_PENALTY_KW = ("罰", "違法", "違反", "檢舉", "申訴")


CASE_PROMPT_POOL = 10   # case results considered when choosing the prompt's cases


def _is_judgment(meta: dict) -> bool:
    return meta.get("source") == "司法院" or (meta.get("category") or "").startswith("裁判書")


def _prompt_cases(plan, pool: list, shown: list) -> list:
    """Cases that go into the prompt.

    Consult / general answers: official Q&A and rulings (勞動部, 臺北市勞動局)
    first, in retrieval order, then judgments. Judgment chunks quote spoken
    testimony and outnumber the official Q&A ~8:1, so they often took both
    slots for colloquial questions (「主管不讓我辭職」 → 2 judgments, while
    「勞工自請辭職應在幾天前預告雇主？」 sat at rank 7). Case-search answers
    keep plain retrieval order; the 「查看相似案例」 list is unchanged.
    """
    n = plan.cases_in_prompt
    if n <= 0:
        return []
    if plan.mode != "consult":
        return shown[:n]
    official = [r for r in pool if not _is_judgment(r[1])]
    judgments = [r for r in pool if _is_judgment(r[1])]
    return (official + judgments)[:n]


def _wants_penalty(query: str, violation: bool | None) -> bool:
    """Employers always get the penalty exposure (it's their legal risk);
    workers when the question is about a violation or asks about penalties."""
    if st.session_state.get("user_role") == "Employer":
        return True
    return bool(violation) or any(k in query for k in _PENALTY_KW)


def _retrieve(vector_fn, kind: str, backend: str, query: str, texts: list, metas: list,
              top_k: int = 5, allow=None, cite_query: str | None = None):
    """Vector search, optionally fused with BM25 via RRF.

    vector_fn(top_k, top_k_chunks) -> [(text, meta, score)]
    allow(meta) -> bool restricts results (e.g. to the laws the intent names).
    cite_query: text scanned for explicit article citations (default *query*).
        Pass the user's own question when *query* carries LLM search terms,
        so a model-written article number can't trigger the citation boost.
    """
    pool = 30

    def _vector_only():
        if allow is None:
            return vector_fn(top_k, 20)
        return [r for r in vector_fn(pool, pool) if allow(r[1])][:top_k]

    if not HYBRID_SEARCH:
        return _vector_only()
    try:
        from hybrid_search import rrf_merge
        vec = vector_fn(pool, pool)
        bm25_idx = _load_bm25(kind, backend, texts, metas).search(query, top_n=pool)
        return rrf_merge(vec, bm25_idx, texts, metas, top_k=top_k,
                         query=cite_query or query, allow=allow)
    except Exception as e:  # keyword layer must never break answering
        print(f"[BM25] fallback to vector-only: {e}", flush=True)
        return _vector_only()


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
from referral_text import REFERRAL_CONTACTS
from prompt_helpers import (
    OUT_OF_SCOPE_TEXT,
    build_system_prompt,
    build_lang_rule,
    build_missing_note,
    build_user_prompt,
    build_case_ctx,
    stream_reply,
)
from intent_router import make_plan, heuristic_intent, detect_laws, INTENTS
from penalties import build_penalty_map, penalties_for, label_paragraphs, applicable_paragraphs
from overtime_calc import overtime_pay
import labor_calc
from scope_guard import keep_in_scope
from clarify_scenarios import build_questions, answered_ids, parse_ask, quoted_ids, scenario_questions
from citation_check import check_answer, format_result

PENALTY_POOL = 10   # law results searched for penalty provisions when asked about 罰則


# ==========================================
# 3b. 意圖判斷 + 情境追問輔助函式
# ==========================================
import json as _json
import re as _re

# Retry only when the stream fails before any text was shown to the user
CLAUDE_MAX_ATTEMPTS = 2
CLAUDE_MODEL = "claude-haiku-5-5"
# Answer budget. At 2048 a long answer (history + penalty articles) was cut
# mid-sentence; the system prompt also asks for a compact answer.
ANSWER_MAX_TOKENS = 4096
# Answer-call thinking: adaptive at low effort. On 12 台北 FAQ questions,
# disabled / low / medium / default effort all cited the expected article on
# the same 10 questions; low matched disabled on speed (4.4 s avg, max 5.7 s)
# while medium/default sometimes ran past 10 s.
# Exception: when the arithmetic is already done in code (【試算結果】),
# thinking adds nothing but time (low still took 8.6-10 s on the overtime
# flow), so those answers are generated without it.
#   ANSWER_THINKING=adaptive | disabled   ANSWER_EFFORT=low | medium | high
_THINK_MODE = os.getenv("ANSWER_THINKING", "adaptive").lower()
_ANSWER_THINKING = {"type": "adaptive"} if _THINK_MODE == "adaptive" else {"type": "disabled"}
_ANSWER_EXTRA = ({"output_config": {"effort": os.getenv("ANSWER_EFFORT", "low")}}
                 if _THINK_MODE == "adaptive" else {})


@st.cache_resource
def _get_anthropic_client(api_key: str):
    """Shared Anthropic client — cached to avoid repeated TLS setup."""
    import anthropic as _ant
    return _ant.Anthropic(api_key=api_key)


# Haiku 5.5 thinks by default, so content[0] may be a ThinkingBlock — only
# text blocks carry the answer.
def _response_text(resp) -> str:
    return "".join(b.text for b in resp.content if b.type == "text").strip()


# Short utility calls (intent JSON, translation) don't benefit from thinking;
# turning it off keeps them fast. Allowed on Haiku 5.5 at effort high or below.
_NO_THINKING = {"type": "disabled"}


def _claude_json_call(prompt_text: str, _label: str = "intent", _attempts: int = 2) -> dict | None:
    """Fire a Claude call and return parsed JSON dict, or None on any failure.

    Retries once on an unparsable reply (rarely the model returns an empty
    ```json``` fence); callers fall back to keyword heuristics on None.
    """
    for _attempt in range(_attempts):
        result = _claude_json_call_once(prompt_text, _label)
        if result is not None:
            return result
    return None


def _claude_json_call_once(prompt_text: str, _label: str) -> dict | None:
    try:
        api_key = ANTHROPIC_API_KEY
        if not api_key:
            print(f"[INTENT] [{_label}] API key 未設定，略過")
            return None
        client = _get_anthropic_client(api_key)
        resp = client.messages.create(
            model=CLAUDE_MODEL,
            max_tokens=2048,   # clarify questions can make the JSON long
            thinking=_NO_THINKING,
            messages=[{"role": "user", "content": prompt_text}],
        )
        text = _response_text(resp)
        print(f"[INTENT] [{_label}] Claude 原始回傳: {text!r}")
        m = _re.search(r'\{.*\}', text, _re.DOTALL)
        if m:
            text = m.group()
        result = _json.loads(text)
        print(f"[INTENT] [{_label}] 解析成功")
        return result
    except Exception as _e:
        print(f"[INTENT] [{_label}] 解析失敗: {_e} (cause: {_e.__cause__!r})")
        return None


# ── Conversation history ─────────────────────────────────────────────────────
# Follow-ups like 「那休息日呢？」 only make sense with the earlier turns: the
# intent call rewrites them into a standalone query (translated_query) for
# retrieval, and the answer call sees the recent turns so it stays consistent
# with numbers the user already gave.
HISTORY_TURNS = 3          # user+assistant pairs kept
_HIST_INTENT_CHARS = 300   # per message, in the intent prompt
_HIST_ANSWER_CHARS = 800   # per assistant message, in the answer call


def _recent(history: list | None) -> list[dict]:
    msgs = [m for m in (history or []) if m.get("role") in ("user", "assistant")]
    return msgs[-2 * HISTORY_TURNS:]


def _clip(text, n: int) -> str:
    text = str(text)
    return text if len(text) <= n else text[:n] + "…（略）"


def _history_text(history: list | None) -> str:
    """Recent turns as plain text for the intent prompt."""
    lines = [f"{'使用者' if m['role'] == 'user' else '助理'}：{_clip(m['content'], _HIST_INTENT_CHARS)}"
             for m in _recent(history)]
    return "\n".join(lines) or "（無）"


def _history_messages(history: list | None) -> list[dict]:
    """Recent turns as API messages: must start with a user turn and alternate."""
    out: list[dict] = []
    for m in _recent(history):
        if not out and m["role"] != "user":
            continue
        if out and out[-1]["role"] == m["role"]:
            out[-1]["content"] += "\n" + str(m["content"])   # merge same-role runs
            continue
        out.append({"role": m["role"], "content": str(m["content"])})
    if out and out[-1]["role"] == "user":                    # next message is ours
        out.pop()
    for m in out:
        if m["role"] == "assistant":
            m["content"] = _clip(m["content"], _HIST_ANSWER_CHARS)
    return out


def _analyze_intent(user_message: str, ui_lang: str, history: list | None = None,
                    clarify_allowed: bool = True) -> dict | None:
    """One Claude call: standalone query, intent, laws, search terms, violation,
    and whether to ask the user for missing facts first (clarify).

    *history* (earlier chat messages) lets the model rewrite a follow-up — or
    the user's answers to a clarifying question — into a standalone query.
    Returns None on failure (callers fall back to keyword heuristics).
    """
    print(f"[INTENT] _analyze_intent 呼叫 | 問句: {user_message!r}")
    prompt = INTENT_ANALYSIS_PROMPT.format(
        history=_history_text(history),
        user_message=user_message,
        ui_lang=ui_lang,
        clarify_allowed="可以" if clarify_allowed else "不可以（已問過，直接依現有資訊回答）",
    )
    _t = time.perf_counter()
    result = _claude_json_call(prompt, _label="analyze_intent")
    # Timed for the response-time log (review item 4-1): retrieval and
    # generation are timed in query_rag_system, this call happens before it.
    st.session_state["_t_intent"] = time.perf_counter() - _t
    if result:
        print(f"[INTENT]   query        = {result.get('translated_query')!r}")
        print(f"[INTENT]   followup={result.get('is_followup')} intent={result.get('intent')!r} "
              f"violation={result.get('violation')} clarify={result.get('clarify')}")
    else:
        print("[INTENT] _analyze_intent: 結果為 None（解析失敗）")
    return result


class ClarifyReply(str):
    """An assistant reply that asks for missing facts before answering.

    A str, so callers that display or save replies keep working; it also
    carries the structured questions, which the chat UI renders as option
    buttons under the message.
    """

    def __new__(cls, text: str, questions: list[dict]):
        obj = super().__new__(cls, text)
        obj.questions = questions
        return obj


_OVERTIME_CALC_IDS = {"o1", "o2", "o3"}
# The tenure question of each scenario (clarify_scenarios.py), for labor_calc.
_TENURE_IDS = {"dismissal": "d3", "resignation": "s1", "annual_leave": "a1", "pension": "p2"}   # wage, day type, hours (clarify_scenarios.py)


def _overtime_ready(analysis: dict) -> bool:
    """True when the overtime facts are complete enough for overtime_calc."""
    ot = analysis.get("overtime") if isinstance(analysis.get("overtime"), dict) else None
    return bool(ot) and overtime_pay(ot.get("day_type"), ot.get("hours"), monthly_wage=ot.get("monthly_wage"),
                                     hourly_wage=ot.get("hourly_wage")) is not None


def _pick_questions(cl: dict, lang: str, known_text: str = "", exclude: set | None = None) -> list[dict]:
    """Clarifying questions from the team's catalogue (clarify_scenarios.py):
    the model only names the question ids, so the same situation is always
    asked with the same wording and options. Questions whose facts already
    appear in *known_text* (the user's messages) are dropped in code — the
    model sometimes re-asked them. Other UI languages use the model's
    translation of those questions when it lines up."""
    ask = [qid for qid, *_ in parse_ask(cl.get("ask"))]
    tr_all = _clean_questions(cl.get("translated"))
    done = answered_ids(known_text) | quoted_ids(cl.get("ask"), known_text) | set(exclude or ())
    keep = [i for i, qid in enumerate(ask) if qid not in done]
    if done & set(ask):
        print(f"[INTENT] 已提供的事實不再追問：{sorted(done & set(ask))}")
    questions = build_questions([ask[i] for i in keep], limit=MAX_CLARIFY_QUESTIONS)
    if lang != "繁體中文" and questions:
        tr = [tr_all[i] for i in keep if i < len(tr_all)] if len(tr_all) == len(ask) else []
        if len(tr) >= len(questions):
            for q, t_ in zip(questions, tr):
                q["q"] = t_["q"]
                if len(t_["options"]) == len(q["options"]):
                    q["options"] = t_["options"]
    return questions


def _clean_questions(raw) -> list[dict]:
    """Validate the model's clarify.questions: [{"q": str, "options": [str]}]."""
    out = []
    for item in raw if isinstance(raw, list) else []:
        if not isinstance(item, dict) or not str(item.get("q") or "").strip():
            continue
        opts = [str(o).strip() for o in (item.get("options") or []) if str(o).strip()]
        out.append({"q": str(item["q"]).strip(), "options": opts[:4]})
    return out[:MAX_CLARIFY_QUESTIONS]


def _clarify_text(questions: list[dict], lang: str) -> str:
    """Clarifying questions as an ordinary chat message; the user answers in
    the chat box in their own words. Options are only shown as a hint."""
    lines = [t(lang, "clarify_lead"), ""]
    for n, q in enumerate(questions, 1):
        hint = f"（{'／'.join(q['options'])}）" if q["options"] else ""
        lines.append(f"{n}. {q['q']}{hint}")
    lines += ["", t(lang, "clarify_hint")]
    return "\n".join(lines)


_LAW_SHORT = {"勞動基準法": "勞基", "勞動基準法施行細則": "細則", "勞工退休金條例": "勞退",
              "勞工職業災害保險及保護法": "災保", "最低工資法": "最低工資", "勞工請假規則": "請假"}


def _short_art(meta: dict) -> str:
    """「勞基§24」 style label for logs."""
    no = str(meta.get("article_no", "")).replace("第", "").replace("條", "").strip()
    return f"{_LAW_SHORT.get(meta.get('source'), meta.get('source', ''))}§{no}"


def _answers_only(reply: str) -> str:
    """「問題：答案；問題：答案」 → 「答案；答案」 (replies in that shape, e.g.
    from older chats that used the option form).

    The question wording is generated per run; only the user's answers should
    reach retrieval. Free-typed replies are returned unchanged."""
    parts = [p for p in reply.split("；") if p.strip()]
    if parts and all("：" in p for p in parts[:-1]):
        return "；".join(p.rsplit("：", 1)[-1].strip() if "：" in p else p.strip() for p in parts)
    return reply


def _mostly_chinese(text: str) -> bool:
    return sum("一" <= c <= "鿿" for c in text) / max(len(text), 1) >= 0.3


_SKIP_PHRASES = {t(l, "clarify_skip").lower() for l in LANGUAGES} | {"直接回答"}


def _is_skip(text: str) -> bool:
    bare = text.strip().strip("。.!！?？「」\"' ").lower()
    if bare in _SKIP_PHRASES:            # 「直接回答」 / "Answer now" / …
        return True
    return len(text) <= SKIP_MAX_LEN and any(kw in text for kw in SKIP_FOLLOWUP_TRIGGERS)


_QUESTION_MARKERS = ("?", "？", "嗎", "怎麼", "如何", "為什麼", "能不能", "可不可以", "是不是")


_THIRD_PERSON = re.compile(r"勞工|雇主|事業單位|員工|受僱者|人員")
_FIRST_PERSON = re.compile(r"我|本人|自己|my\b|\bI\b|\bme\b", re.I)


def _is_general_question(text: str) -> bool:
    """A question about the rules in the third person (「勞工因故未於休假日出席
    教育訓練，是否以曠工論？」), not about the asker's own situation. The
    answer covers the cases; asking 「您在公司工作多久了？」 makes no sense —
    on the 台北 FAQ sample 6 of 20 such questions were asked about their
    situation, and 「直接回答」 then gave a less complete answer."""
    return bool(_THIRD_PERSON.search(text)) and not _FIRST_PERSON.search(text)


def _is_fact_reply(text: str) -> bool:
    """A short statement with no question in it: right after a clarifying
    question it adds facts to the original question, even when it doesn't
    answer the questions we asked (「勞退新制，月薪4萬」 after being asked
    about notice and payment was taken as a new question about 勞退)."""
    s = text.strip()
    return 0 < len(s) <= 40 and not any(m in s for m in _QUESTION_MARKERS)


# ── Demo 回答引擎（組員 commit 55e5f06；2026-12-04 整合）────────────────────
# 不呼叫 LLM：回答由 ddgs 網路搜尋（政府網站）＋本機法條比對整理成固定版面。
# 用於沒有 API key 時看前台；回答不是由本系統資料庫檢索生成，畫面上會註明。
_DEMO_OUT_KW = ("性別平等", "性平", "性騷擾", "勞保", "勞工保險", "sexual harassment", "gender equality")


def _demo_cases(prompt: str, k: int = 3) -> list:
    """Demo 相似案例：先用 ddgs 搜勞動部／司法院網頁；失敗再從本機案例以字元重疊挑 k 筆。格式同後端 (text, meta, score)。"""
    try:
        from search_backend import web_search_smart
        web, _ = web_search_smart(prompt, "case", k)
        if web:
            return [(d["content"], {"ctype": "web", "title": d["title"], "source": d["source"],
                                    "url": d["url"], "display_text": d["content"]}, None) for d in web]
    except Exception as e:
        print(f"[DEMO] 相似案例網路搜尋失敗，改用本機：{e!r}", flush=True)
    import search_backend as _sb
    grams = {prompt[i:i + 2] for i in range(len(prompt) - 1)}
    scored = []
    for d in _sb._docs()[1]:
        txt = (d["title"] + d["content"])[:600]
        hit = sum(1 for g in grams if g in txt)
        if hit:
            scored.append((hit, d))
    scored.sort(key=lambda x: -x[0])
    return [(d["content"][:400], {"ctype": d["ctype"], "title": d["title"], "source": d["source"],
                                  "url": d["url"], "date": d["date"], "display_text": d["content"]}, None)
            for _, d in scored[:k]]


def _web_answer_text(prompt: str) -> str | None:
    """Demo 回答：ddgs 網路搜尋（政府網站）＋本機法條比對整理成固定版面；失敗回傳 None。"""
    lang = st.session_state.ui_lang
    try:
        from search_backend import web_search_smart
        web, used_q = web_search_smart(prompt, "all", 5)   # 口語問句先改寫成法律關鍵字
    except Exception as e:  # 沒裝 ddgs、沒網路、被限流
        print(f"[DEMO] 網路搜尋失敗：{e!r}", flush=True)
        return None
    import search_backend as _sb
    from citation_check import find_citations
    law_index = {(d["source"], d["article"]): d for d in _sb._docs()[0]}
    laws, seen = [], set()
    # 法條依據：先取網頁摘要中提到、且資料庫有收錄的條文，不足再用本機比對補
    for c in find_citations(" ".join(d.get("content", "") for d in web)):
        key = (c.law, c.article_no.replace("第", "").replace("條", "").strip())
        if key in law_index and key not in seen:
            seen.add(key)
            laws.append(law_index[key])
        if len(laws) >= 4:
            break
    if len(laws) < 3:
        laws += [d for d in _sb.search(used_q, "law", 3) if (d["source"], d["article"]) not in seen][: 3 - len(laws)]
    lines = ["### 結論與做法", t(lang, "demo_web_intro"), "", f"_{t(lang, 'demo_search_terms')}：{used_q}_", ""]
    if web:
        for d in web:
            snippet = (d.get("content") or "").replace("\n", " ")[:160]
            lines.append(f"- [{d['title']}]({d['url']})（{d['source']}）：{snippet}")
    else:
        lines.append(t(lang, "search_no_results"))
    lines += ["", "### 法條依據"]
    if laws:
        for d in laws:
            first = (d.get("content") or "").split("。")[0][:80]
            lines.append(f"- {d['title']}：{first}。")
    else:
        lines.append("- " + t(lang, "search_no_results"))
    return "\n".join(lines)


def _demo_answer(prompt: str) -> Iterator[str]:
    """Demo 回答：超出範圍關鍵字 → 固定轉介；其餘用網路搜尋整理，失敗時顯示示意內容。模擬串流輸出。"""
    if any(k in prompt for k in _DEMO_OUT_KW):
        text = OUT_OF_SCOPE_TEXT
    else:
        text = _web_answer_text(prompt) or (
            "### 結論與做法\n"
            f"（Demo 模式示意回答）您詢問的是：「{prompt}」。\n\n"
            "### 法條依據\n- （Demo 模式無法取得網路搜尋結果）\n\n"
            + t(st.session_state.ui_lang, "demo_web_fallback"))
    for i in range(0, len(text), 8):
        yield text[i:i + 8]
        time.sleep(0.01)


def _handle_prompt(prompt: str, persona: str, lang: str) -> str | Iterator[str]:
    """Route a user message: ask for missing facts first, or answer.

    Flow (design doc step 3, generalised from the old overtime-only follow-up):
      - The intent call decides whether facts the user hasn't given would
        change the answer. If so, reply with up to 3 clarifying questions
        (ClarifyReply, shown with option buttons) instead of answering.
      - The user's reply goes through the same call; with the conversation
        history it is rewritten into one complete question (original question
        + answers). At most MAX_FOLLOWUP_ROUNDS rounds.
      - Skipping (「直接回答」) or running out of rounds gives a general answer
        that says which facts would change it.
    """
    if _engine_is_demo():   # Demo 引擎：不呼叫 LLM，也不追問
        st.session_state.intent_ctx = None
        st.session_state["_pending_cases"] = _demo_cases(prompt)
        st.session_state["_show_cases"] = False
        return _demo_answer(prompt)

    msgs = st.session_state.messages
    history = msgs[:-1] if msgs and msgs[-1].get("role") == "user" else list(msgs)
    ctx = st.session_state.intent_ctx   # set while we're waiting for clarifying answers
    print(f"[INTENT] ── _handle_prompt ── {prompt!r} | 補問中={'是' if ctx else '否'}")

    if not ENABLE_INTENT_DETECTION:
        st.session_state.intent_ctx = None
        intent, laws = heuristic_intent(prompt), detect_laws(prompt)
        print(f"[INTENT] 功能關閉 → 關鍵字分類 intent={intent!r} laws={laws}")
        return query_rag_system(prompt, persona, lang, intent=intent, laws=laws, history=history)

    if ctx and _is_skip(prompt):
        print("[INTENT] 使用者跳過補問 → 一般說明")
        st.session_state.intent_ctx = None
        return _answer(ctx["query"], ctx["analysis"], persona, lang, history,
                       unanswered=ctx["questions"], search=ctx.get("search"))

    rounds = ctx["rounds"] if ctx else 0
    analysis = _analyze_intent(prompt, lang, history,
                               clarify_allowed=rounds < MAX_FOLLOWUP_ROUNDS)
    if analysis is None:                  # LLM call / JSON failed → keyword fallback
        st.session_state.intent_ctx = None
        intent, laws = heuristic_intent(prompt), detect_laws(prompt)
        return query_rag_system(prompt, persona, lang, intent=intent, laws=laws, history=history)

    if ctx and not analysis.get("is_followup") and _is_fact_reply(prompt):
        # The model read a bare statement as a new question; it supplements the
        # original one. Keep the original analysis (intent, laws, scenario) and
        # take only newly stated overtime facts from this call.
        print(f"[INTENT] 補問後的陳述句 {prompt!r} 被判為新問題 → 改為補充原問題")
        new = analysis
        analysis = dict(ctx["analysis"])
        for key in ("overtime", "calc"):
            got = new.get(key) if isinstance(new.get(key), dict) else {}
            if got:
                old = analysis.get(key) if isinstance(analysis.get(key), dict) else {}
                analysis[key] = {**old, **{k: v for k, v in got.items() if v is not None}}
        analysis["is_followup"] = True
        analysis["translated_query"] = f"{ctx['query']}（補充：{prompt}）"

    if ctx and not analysis.get("is_followup"):
        rounds = 0                        # the user moved on to a new question
    query = analysis.get("translated_query") or prompt
    if not analysis.get("is_followup") and _mostly_chinese(prompt):
        # A standalone Chinese question is searched verbatim: the model's copy
        # sometimes changes punctuation or a word, which shifts retrieval.
        query = prompt
    if ctx and analysis.get("is_followup"):
        # Answers to our clarifying questions: search with the original question
        # plus the answers joined in code. The model's rewrite (query) still
        # goes to the answer call, but it varies per run, and so did retrieval.
        search = f"{ctx['search']}；{_answers_only(prompt)}"
        # The rewrite can drop a terse reply (「不是」 vanished, and the answer said
        # the fact was unknown), so the answer call also gets it verbatim.
        query += f"（系統追問：{'／'.join(q['q'] for q in ctx['questions'])} 使用者回答：{prompt}）"
    else:
        search = query
    cl = analysis.get("clarify") or {}
    known = "\n".join([str(m.get("content", "")) for m in history if m.get("role") == "user"] + [prompt])
    # Questions already asked in an earlier round count as answered once the
    # user has replied, even tersely (「5萬 休息日 沒有」 answered 責任制 with
    # 「沒有」, and the next round asked it again). Not answering one = skip.
    asked_before = set(ctx.get("asked", [])) if ctx and analysis.get("is_followup") else set()
    given = answered_ids(known) | quoted_ids(cl.get("ask"), known)
    questions = _pick_questions(cl, lang, known, exclude=asked_before)
    print(f"[INTENT] 情境={cl.get('scenario')!r} ask={cl.get('ask')} 已問過={sorted(asked_before)}")
    if isinstance(analysis.get("overtime"), dict):
        # The user wants their overtime pay: only wage, day type and hours change
        # the amount. Evidence / 責任制 questions (o4, o5) are covered in the
        # answer — 「月薪 36,000，上週六被叫去加班」 was asked both.
        # Asked from what overtime_calc still lacks, so a missing fact the model
        # didn't pick (e.g. hours) is still asked.
        ot = analysis["overtime"]
        lacking = [qid for qid, have in (("o1", ot.get("monthly_wage") or ot.get("hourly_wage")),
                                         ("o2", ot.get("day_type")), ("o3", ot.get("hours")))
                   if not have and qid not in asked_before and qid not in given]
        dropped = [q["id"] for q in questions if q["id"] not in lacking]
        if dropped:
            print(f"[INTENT] 加班費試算只問計算所需的事實，略過：{dropped}")
        questions = build_questions(lacking, limit=MAX_CLARIFY_QUESTIONS) if lang == "繁體中文" else \
            [q for q in questions if q["id"] in lacking]
    elif isinstance(analysis.get("calc"), dict) and analysis["calc"].get("type") in labor_calc.CALC_TYPES:
        # Severance / annual leave / notice period: ask only what labor_calc
        # still lacks (tenure, and for severance wage and 新制/舊制).
        tenure_id = _TENURE_IDS.get(cl.get("scenario"), "g2")
        fact_ids = {"tenure": tenure_id, "wage": "d8", "pension": "d7"}
        lacking = [fact_ids[f] for f in labor_calc.missing_facts(analysis["calc"])]
        lacking = [qid for qid in lacking if qid not in asked_before and qid not in given]
        dropped = [q["id"] for q in questions if q["id"] not in lacking]
        if dropped:
            print(f"[INTENT] {analysis['calc']['type']} 試算只問計算所需的事實，略過：{dropped}")
        questions = build_questions(lacking, limit=MAX_CLARIFY_QUESTIONS) if lang == "繁體中文" else \
            [q for q in questions if q["id"] in lacking]
    else:
        kept = scenario_questions(cl.get("scenario"), questions)
        if len(kept) < len(questions):
            print(f"[INTENT] 沒有專屬情境或屬通用題，略過：{[q['id'] for q in questions if q not in kept]}")
        questions = kept
    needs = bool(cl.get("needed")) and bool(questions) and analysis.get("intent") == "solve_problem"
    if needs and not ctx and _is_general_question(prompt):
        print(f"[INTENT] 第三人稱的一般問題 → 不反問，直接回答（模型挑了 {[q['id'] for q in questions]}）")
        needs, questions = False, []
    if needs and labor_calc.compute(analysis.get("calc"), cl.get("scenario")) is not None:
        print("[INTENT] 試算所需資料已齊全 → 不再追問")
        needs, questions = False, []
    if needs and _overtime_ready(analysis):
        # Wage, day type and hours are known: the pay can be computed, so answer
        # instead of asking about evidence or exemptions (covered in the answer).
        print("[INTENT] 加班費試算所需資料已齊全 → 不再追問")
        needs, questions = False, []

    if needs and rounds < MAX_FOLLOWUP_ROUNDS:
        print(f"[INTENT] 分支: 補問 (round={rounds + 1}) | {[q['q'] for q in questions]}")
        st.session_state.intent_ctx = {"query": query, "search": search, "rounds": rounds + 1,
                                       "questions": questions, "analysis": analysis,
                                       "asked": sorted(asked_before | {q["id"] for q in questions})}
        st.session_state["_pending_cases"] = None
        _ti = st.session_state.pop("_t_intent", 0.0) or 0.0
        _rag_logger.info(f"q={prompt[:25]!r} clarify intent_call={_ti:.3f}s e2e={_ti:.3f}s "
                         f"asked={[q['id'] for q in questions]}")
        return ClarifyReply(_clarify_text(questions, lang), questions)

    st.session_state.intent_ctx = None
    return _answer(query, analysis, persona, lang, history,
                   unanswered=questions if needs else [], search=search)


def _answer(query: str, analysis: dict, persona: str, lang: str, history: list,
            unanswered: list[dict] | None = None, search: str | None = None):
    """Retrieve + generate for a standalone *query*. *unanswered* clarifying
    questions switch the answer to the general format and are listed as the
    information still needed. *search* (default: query) is the retrieval text."""
    intent = analysis.get("intent") if analysis.get("intent") in INTENTS else heuristic_intent(query)
    if intent == "out_of_scope" and keep_in_scope(query):
        # The intent call's scope varies run to run (「勞工是否可請安胎假？」); a
        # labor-condition question naming no out-of-scope subject is answered.
        print(f"[INTENT] 意圖判為範圍外，但問題屬勞動條件且未提到範圍外主題 → 改為回答")
        intent = heuristic_intent(query)
    laws = analysis.get("laws") or detect_laws(query)
    missing = [q["q"] for q in (unanswered or [])]
    # Overtime pay is computed in code (overtime_calc.py): same facts, same numbers.
    ot = analysis.get("overtime") if isinstance(analysis.get("overtime"), dict) else {}
    calc = overtime_pay(ot.get("day_type"), ot.get("hours"),
                        monthly_wage=ot.get("monthly_wage"), hourly_wage=ot.get("hourly_wage")) if ot else None
    # Severance / annual leave / notice period likewise (labor_calc.py).
    lcalc = None if calc else labor_calc.compute(analysis.get("calc"),
                                                 (analysis.get("clarify") or {}).get("scenario"))
    print(f"[INTENT] 分支: 回答 | intent={intent!r} laws={laws} general={bool(missing)} "
          f"calc={calc.total if calc else (lcalc.result if lcalc else None)}")
    return query_rag_system(query, persona, lang, search_query_override=search or query,
                            intent=intent, laws=laws,
                            violation=analysis.get("violation"), history=history,
                            missing_fields=missing or None, general=bool(missing),
                            calc_note=calc.as_prompt() if calc else (lcalc.as_prompt() if lcalc else ""))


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
    intent: str = "solve_problem",
    laws: list[str] | None = None,
    search_terms: list[str] | None = None,
    history: list | None = None,
    violation: bool | None = None,
    general: bool = False,
    calc_note: str = "",
) -> str | Iterator[str]:
    """Run retrieval eagerly, then return a generator that streams the answer.

    Returns a plain string for early errors (missing API key, retrieval failure)
    and for out-of-scope questions (fixed referral text, no retrieval/LLM).

    intent / laws: from _analyze_intent (or keyword fallback); they pick the
        corpora, result counts, whether cases enter the prompt, and the answer
        format — see intent_router.make_plan.

    search_terms: optional statutory wording appended to the law search query.
        The app no longer passes it: LLM-generated terms raised law Hit@5 only
        73% → 75% (73-79% over 10 runs, 84 台北 FAQ questions) but made the
        retrieved — and cited — articles differ every time the same question
        was asked. Kept for experiments (eval/eval_retrieval.py +terms column).
    history: earlier chat messages; the last few turns go into the answer
        call so follow-ups stay consistent (retrieval uses the rewritten
        standalone query from _analyze_intent instead).
    violation: intent call's judgement that the question involves a possible
        violation; decides (with the user role) whether penalty articles for
        the retrieved articles are added — see penalties.py.
    search_query_override: pre-translated Chinese query from _analyze_intent;
        if provided, the internal translation call is skipped.
    missing_fields: facts the user didn't give (the unanswered clarifying
        questions); listed in the prompt so the model doesn't assume them.
    calc_note: 【試算結果】 block computed in code (overtime_calc.py /
        labor_calc.py); the model
        must use its numbers instead of doing the arithmetic.
    general: the user skipped the clarifying questions; a consult answer uses
        the 「一般說明」 format (no 結論 the facts can't support).
    """
    plan = make_plan(intent, laws)
    if plan is None:
        _rag_logger.info(f"q={user_prompt[:25]!r} intent=out_of_scope → fixed referral, no retrieval")
        st.session_state["_pending_cases"] = None
        return OUT_OF_SCOPE_TEXT

    try:
        api_key = ANTHROPIC_API_KEY
        if not api_key:
            return t(ui_lang, "err_no_api_key")

        _t0 = time.perf_counter()
        _t_intent = st.session_state.pop("_t_intent", 0.0) or 0.0   # this turn's intent call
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
                    search_query = _response_text(client.messages.create(
                        model=CLAUDE_MODEL,
                        max_tokens=512,
                        thinking=_NO_THINKING,
                        messages=[{"role": "user", "content": f"請將以下使用者問題翻譯成繁體中文，只需要輸出翻譯結果，不要加任何說明：\n\n{user_prompt}"}],
                    )) or user_prompt
                except Exception:
                    search_query = user_prompt
        _t_trans = time.perf_counter()

        _backend = "chroma" if _use_chroma else "numpy"
        law_query = " ".join([search_query, *(search_terms or [])])
        if _use_chroma:
            _law_vec = lambda k, kc: _chroma_search(model, law_col, law_query, top_k=k, _top_k_chunks=kc)
        else:
            _law_vec = lambda k, kc: _search(model, law_query, law_emb, law_texts, law_metas, top_k=k, _top_k_chunks=kc)
        # A few extra results are kept only for the penalty lookup below.
        l_pool = _retrieve(_law_vec, "law", _backend, law_query, law_texts, law_metas,
                           top_k=max(plan.law_k, PENALTY_POOL), cite_query=search_query)
        l_results = l_pool[:plan.law_k]
        _t_law_search = time.perf_counter()

        fired_mutex: set = set()
        for rule in (FORCE_ARTICLE_RULES if plan.force_rules else []):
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

        # Penalty provisions cite articles only by number, so retrieval rarely
        # finds them; look them up from the retrieved articles instead.
        pen_results = []
        if _wants_penalty(search_query, violation):
            pmap, first = _penalty_index(_backend, law_texts, law_metas)
            # Asked about penalties outright: the violated article may sit just
            # below the top results (e.g. 勞基法 §70 for 「不訂工作規則有罰則嗎」).
            asks = any(k in search_query for k in _PENALTY_KW)
            src = l_results + (l_pool[plan.law_k:] if asks else [])
            # 最低工資法 §17 is mapped from every article of that act, so a stray
            # hit (「月薪 5 萬」 retrieving §5) attached it to overtime answers.
            # Keep it only when the question is about the minimum wage.
            about_min_wage = ("最低工資法" in plan.laws
                              or any(k in search_query for k in ("最低工資", "基本工資")))
            pen_results = [first[k] for k in penalties_for(src, pmap)
                           if k in first and (k[0] != "最低工資法" or about_min_wage)]
        _t_force_l = time.perf_counter()

        if _use_chroma:
            _case_vec = lambda k, kc: _chroma_search(model, cases_col, search_query, top_k=k, _top_k_chunks=kc)
        else:
            _case_vec = lambda k, kc: _search(model, search_query, case_emb, case_texts, case_metas, top_k=k, _top_k_chunks=kc)
        # A wider pool so the consult prompt can prefer official Q&A / rulings
        # that rank just below the judgments (see _prompt_cases).
        c_pool = _retrieve(_case_vec, "cases", _backend, search_query, case_texts, case_metas,
                           top_k=max(plan.case_k, CASE_PROMPT_POOL))
        c_results = c_pool[:plan.case_k]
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
        for d, m in pen_results:
            display = label_paragraphs(m.get("display_text", d))
            applies = applicable_paragraphs(m.get("display_text", d),
                                            [lm.get("article_no") for _, lm, _ in src
                                             if lm.get("source") == m.get("source")])
            if applies:
                display += f"\n【適用項次】：{applies}"
            law_ctx += (f"【罰則條文】（違反上列條文時的罰鍰）：{display}\n"
                        f"【條號】：{m.get('source', '')} {m.get('article_no', '')}\n\n")

        # Cases go into the prompt per the plan (find_cases: all 5, consult: top 2,
        # law lookup: none); the full list is also kept for the "查看相似案例" button.
        case_ctx = build_case_ctx(_prompt_cases(plan, c_pool, c_results))
        st.session_state["_pending_cases"] = c_results
        st.session_state["_show_cases"]    = False

        # 回答語言邏輯：永遠跟著 UI 語言選項走。
        lang_rule = build_lang_rule(ui_lang, LANGUAGES.get(ui_lang, "Traditional Chinese"))

        # Facts still missing after the clarifying round(s), so the model
        # won't invent numbers or pick one scenario.
        missing_note = build_missing_note("；".join(missing_fields or []))
        if calc_note:
            missing_note += "\n" + calc_note
        mode = "general" if general and plan.mode == "consult" else plan.mode

        final_prompt = build_user_prompt(law_ctx, user_prompt, lang_rule, missing_note,
                                         case_ctx=case_ctx, mode=mode)
        if keep_in_scope(user_prompt):
            # Same rule for the answer call's own <scope> (scope_guard.py): it
            # referred 投票日放假 (§37) and 外籍移工 退休準備金 (§56) on some runs.
            final_prompt += "\n\n（系統判定：本題屬於本系統的資料範圍，<scope> 寫 IN；資料不足之處在回答中說明。）"
        _t_prompt = time.perf_counter()

    except Exception as e:
        return f"🚨 異常：{str(e)}"

    _stats = {"t_first": None, "usage": None, "retries": 0, "stop": None}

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
                    max_tokens=ANSWER_MAX_TOKENS,
                    thinking=_NO_THINKING if calc_note else _ANSWER_THINKING,
                    **({} if calc_note else _ANSWER_EXTRA),
                    system=system_prompt,
                    messages=[*_history_messages(history),
                              {"role": "user", "content": final_prompt}],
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
                        _stats["stop"] = final_msg.stop_reason
                return
            except Exception as e:
                if emitted or attempt == CLAUDE_MAX_ATTEMPTS:
                    raise
                _stats["retries"] += 1
                print(f"[CLAUDE] 第 {attempt} 次呼叫失敗，重試：{e}", flush=True)

    def _stream() -> Iterator[str]:
        """Stream the <answer> body; OUT scope gets the fixed referral text instead."""
        is_out = False
        _answer_parts: list[str] = []
        try:
            for piece in stream_reply(_raw()):
                # stream_reply yields the OUT_OF_SCOPE_TEXT object itself for OUT scope
                is_out = is_out or piece is OUT_OF_SCOPE_TEXT
                _answer_parts.append(piece)
                yield piece
        except Exception as e:
            _rag_logger.info(
                f"q={user_prompt[:25]!r} ERROR after {time.perf_counter()-_t_prompt:.3f}s "
                f"retries={_stats['retries']} shown={_stats['t_first'] is not None} err={e!r}"
            )
            yield f"\n\n🚨 回答中斷（{type(e).__name__}），請再問一次。"
            return

        _t_claude = time.perf_counter()
        _t_first  = _stats["t_first"]
        _usage    = _stats["usage"]

        # Token usage (Anthropic SDK: usage.input_tokens / output_tokens)
        _input_tok  = int(getattr(_usage, "input_tokens",  0) or 0)
        _output_tok = int(getattr(_usage, "output_tokens", 0) or 0)

        _rag_logger.info(
            f"q={user_prompt[:25]!r} zh={_is_chinese(user_prompt)} "
            # intent_call happens before retrieval; e2e = intent_call + total
            f"intent_call={_t_intent:.3f}s e2e={_t_intent + (_t_claude - _t0):.3f}s "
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
            f"scope={'OUT' if is_out else 'IN'} retries={_stats['retries']} stop={_stats['stop']} "
            f"think={'off' if calc_note else _THINK_MODE + '/' + _ANSWER_EXTRA.get('output_config', {}).get('effort', '-')} "
            f"intent={plan.intent} laws={','.join(plan.laws)} "
            # Which articles went into the prompt, to tell retrieval variation
            # apart from the model's own choice of what to cite.
            f"arts={','.join(_short_art(m) for _, m, _ in l_results)} "
            f"pen={','.join(_short_art(m) for _, m in pen_results)}"
        )

        if _stats["stop"] == "max_tokens":
            # Never end silently mid-sentence (it happened at the old 2048 cap).
            yield "\n\n⚠️ 回答超過長度上限而被截斷，請把問題拆成較小的部分再問一次。"

        if not is_out:
            # Review item 2-4: check every cited article against the database.
            try:
                _chk = check_answer("".join(_answer_parts), _article_db(_backend, law_texts, law_metas))
                _rag_logger.info(f"q={user_prompt[:25]!r} citations={_chk.checked} "
                                 f"problems={len(_chk.problems)} {_chk.problems}")
                yield format_result(_chk)
            except Exception as e:  # the check must never break an answer
                print(f"[CITE] check failed: {e!r}", flush=True)

        # 轉介與免責由前端 _render_answer() 依介面語言與問句城市顯示，不再附在串流內容後面。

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
            st.session_state.intent_ctx = None   # drop a pending clarification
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
            st.session_state.intent_ctx = None   # drop a pending clarification
            st.session_state.current_chat_id  = None
            st.rerun()

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown(
        f"<p style='text-align:center; color:#7a6e58; font-size:0.85rem;'>"
        f"{t(lang, 'landing_caption').format(username=st.session_state.username)}</p>",
        unsafe_allow_html=True,
    )


# ==========================================
# 5b. 頁面：法條與案例查詢 (review items C1–C6)
# ==========================================
@st.cache_resource(show_spinner="正在準備查詢索引…")
def _search_corpora():
    """Corpus objects for search_core, sharing the chat's model, vectors and
    BM25 indexes (same artifacts, same chunk order)."""
    from search_core import Corpus
    a = _load_artifacts()
    out = {}
    for kind in ("law", "cases"):
        emb, texts, metas, _ = a[kind]
        out[kind] = Corpus(kind, emb, texts, metas, _load_bm25(kind, _startup_backend, texts, metas))
    return a["model"], out


def show_search_page():
    from search_core import search, MIN_SIM
    render_language_switcher()
    lang = st.session_state.ui_lang
    with st.sidebar:
        if st.button(t(lang, "search_back"), use_container_width=True):
            st.session_state.page = "Chat"
            st.rerun()

    st.markdown(
        "<div style='border-bottom:2px solid #e6dece; padding-bottom:0.6rem; margin-bottom:0.8rem;'>"
        f"<h2 style='color:#1a3a28; font-size:1.35rem; font-weight:700; margin:0;'>{t(lang, 'search_btn')}</h2>"
        f"<span style='color:#7a6e58; font-size:0.85rem;'>{t(lang, 'search_sub')}</span></div>",
        unsafe_allow_html=True,
    )
    scope_label = {"全部": t(lang, "search_all"), "法條": t(lang, "search_law"), "案例": t(lang, "search_case")}
    with st.form("search_form"):
        query = st.text_input(t(lang, "search_label"), placeholder=t(lang, "search_ph"))
        c1, c2 = st.columns([3, 2])
        scope = c1.radio(t(lang, "search_scope"), ["全部", "法條", "案例"], horizontal=True,
                         format_func=scope_label.get)
        k = c2.slider(t(lang, "search_k"), 5, 10, 5)
        submitted = st.form_submit_button(t(lang, "search_go"), type="primary")
    if submitted:
        st.session_state["_search"] = (query, scope, k)
    if not st.session_state.get("_search"):
        return
    query, scope, k = st.session_state["_search"]
    if not query.strip():
        st.info(t(lang, "search_empty"))
        return

    model, corpora = _search_corpora()
    t0 = time.perf_counter()
    results = search(query, model, corpora, scope=scope, k=k)
    _rag_logger.info(f"search q={query[:25]!r} scope={scope} k={k} "
                     f"hits={ {s: len(v) for s, v in results.items()} } {time.perf_counter() - t0:.3f}s")

    icons = {"法條": "📜", "函釋": "📑", "問答": "💬", "判決": "⚖️"}
    type_label = {"法條": t(lang, "type_law"), "函釋": t(lang, "type_fint"),
                  "問答": t(lang, "type_faq"), "判決": t(lang, "type_judg")}
    for section, items in results.items():
        st.markdown(f"#### {scope_label.get(section, section)}（{len(items)}）")
        if not items:
            st.info(t(lang, "search_none"))
            continue
        for it in items:
            tag = t(lang, "search_pinned") if it["pinned"] else f"{t(lang, 'search_sim')} {it['sim']:.2f}"
            st.markdown(f"**{icons.get(it['type'], '📄')} 〔{type_label.get(it['type'], it['type'])}〕{it['label']}**  "
                        f"<br><span style='color:#7a6e58; font-size:0.82rem;'>{it['source']}　·　{tag}</span>",
                        unsafe_allow_html=True)
            st.markdown(it["summary"])
            if it["url"]:
                st.markdown(f"[{t(lang, 'search_link')}]({it['url']})")
            with st.expander(t(lang, "search_full")):
                st.markdown(it["full"])
            st.divider()
    st.caption(t(lang, "search_caption").format(law=f"{MIN_SIM['law']:.2f}", case=f"{MIN_SIM['cases']:.2f}"))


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
            bits.append(f"📞 [{c['phone']}](tel:{c['phone'].replace('-', '')})")
        if c["url"]:
            bits.append(f"🌐 [{t(lang, 'ref_website')}]({c['url']})")
        lines.append("- " + "　".join(bits))
    st.info("\n".join(lines))


def _render_answer(msg: dict, lang: str) -> None:
    """回答版面：回答內容（含引用核對）→ 轉介（依問句城市）→ 免責。超出範圍改顯示多語轉介版面。

    回答內容原樣顯示：回答有 諮詢／一般說明／案例／法條 四種格式，不重新拆段。
    """
    if msg.get("scope") == "OUT":
        st.markdown(f"#### {t(lang, 'sec_out_of_scope')}")
        st.markdown(t(lang, "out_of_scope_msg"))
        _render_referral(lang, out_of_scope=True, city=msg.get("city"))
        st.caption(t(lang, "disclaimer"))
        return
    st.markdown(msg["content"])
    _render_referral(lang, city=msg.get("city"))
    st.caption(t(lang, "disclaimer"))


def _export_extras(msg: dict, lang: str) -> str:
    """匯出時附在回答後面的內容：轉介、免責（與畫面一致，使用目前語言）。引用核對已在回答內容中。"""
    if msg.get("error") or not msg.get("scope"):
        return ""
    out = [f"**{t(lang, 'ref_title')}**"]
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


def _case_ctype(meta: dict) -> str:
    """案例類型 → i18n key case_type_<ctype>（judgment / interpretation / qa / local / web）。"""
    if meta.get("ctype"):
        return meta["ctype"]
    src, cat = meta.get("source", ""), meta.get("category", "") or ""
    if src == "司法院" or cat.startswith("裁判書"):
        return "judgment"
    if "函釋" in cat:
        return "interpretation"
    return "local" if "台北" in src or "臺北" in src else "qa"


def _render_case_results(c_results: list, lang: str) -> None:
    """相似案例卡片：類型標籤、標題（案號）、來源／日期、150 字摘要、全文、原文連結。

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
    for n, (text, meta, _score) in enumerate(c_results):
        title = meta.get("title") or f"{meta.get('source', '')} {meta.get('category', '')}".strip()
        source, category = meta.get("source") or "", meta.get("category") or ""
        date, url = meta.get("date") or "", meta.get("url") or ""
        body = (meta.get("display_text") or text or "").strip()
        body = re.sub(r"^【[^】]*】\s*", "", body)
        summary = body[:150] + ("…" if len(body) > 150 else "")
        with st.expander(f"{t(lang, 'case_type_' + _case_ctype(meta))}｜{title}", expanded=(n == 0)):
            info = [f"**{t(lang, 'label_source')}**：{source}" + (f"（{category}）" if category else "")]
            if date:
                info.append(f"**{t(lang, 'label_date')}**：{date}")
            st.markdown("　·　".join(info))
            st.markdown(f"> {summary}")
            if len(body) > 150 and st.toggle(t(lang, "btn_show_full_text"), key=f"case_full_{n}"):
                with st.container(height=300):
                    st.markdown(body)
            if url:
                st.markdown(f"[{t(lang, 'link_view_source')}]({url})")


# ==========================================
# 6. 頁面三：AI 聊天室 (Chat Room)
#    版面：組員 commit 55e5f06（ChatGPT 風格、匯出、處理階段、重新產生）；
#    流程：對話式追問、引用核對、意圖分流等後端功能。
# ==========================================
def show_chat_room():
    render_language_switcher()
    lang = st.session_state.ui_lang
    # 處理中：第一輪記下問題後 rerun，第二輪在輸入元件都 disabled 的狀態下產生回答（覆核 4-5）
    _busy = st.session_state.get("_busy_prompt") is not None

    persona = build_system_prompt(st.session_state.user_role)
    if st.session_state.user_role == "Employee":
        title = t(lang, "chat_title_employee")
        btns = [(t(lang, f"qe_btn{i}"), t(lang, f"qe_q{i}")) for i in range(1, 5)]
    else:
        title = t(lang, "chat_title_employer")
        btns = [(t(lang, f"qr_btn{i}"), t(lang, f"qr_q{i}")) for i in range(1, 5)]

    role_label = t(lang, "role_label_employee" if st.session_state.user_role == "Employee" else "role_label_employer")

    def _reset_chat():
        st.session_state.messages = []
        st.session_state.current_chat_id = None
        st.session_state.intent_ctx = None   # drop a pending clarification
        st.session_state["_pending_cases"] = None
        st.session_state["_show_cases"] = False

    # --- 側邊欄 ---
    with st.sidebar:
        st.markdown(
            "<div style='padding:0.6rem 0 0.2rem; text-align:center;'>"
            "<span style='font-size:1.6rem;'>⚖️</span>"
            f"<p style='color:#d4e8da; font-size:0.78rem; margin:0.3rem 0 0;"
            f" letter-spacing:0.5px; opacity:0.75;'>{t(lang, 'sidebar_title')}</p>"
            "</div>",
            unsafe_allow_html=True,
        )
        st.divider()
        st.markdown(
            f"<p style='color:#a8c8b0; font-size:0.8rem; margin-bottom:0.15rem;'>"
            f"👤 {st.session_state.username}</p>"
            f"<p style='color:#c9a84c; font-size:0.78rem; margin-bottom:0.8rem;"
            f" font-weight:500;'>[ {role_label} ]</p>",
            unsafe_allow_html=True,
        )

        if st.button(t(lang, "btn_new_chat"), use_container_width=True, disabled=_busy, key="new_chat_btn"):
            _reset_chat()
            st.rerun()

        if st.button(t(lang, "search_btn"), use_container_width=True, key="open_search_btn", disabled=_busy):
            st.session_state.page = "Search"
            st.rerun()

        if st.button(t(lang, "btn_switch_role"), use_container_width=True, disabled=_busy):
            _reset_chat()
            st.session_state.page = "Landing"
            st.rerun()

        if st.button(t(lang, "btn_logout"), use_container_width=True, disabled=_busy):
            for k in ["logged_in", "username", "user_role", "messages", "current_chat_id"]:
                st.session_state[k] = defaults[k]
            st.session_state.intent_ctx = None
            st.session_state["_pending_cases"] = None
            st.session_state["_show_cases"] = False
            st.session_state.page = "Login"
            st.rerun()

        st.divider()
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
                    st.session_state.messages = load_chat(st.session_state.username, cid)
                    st.session_state.intent_ctx = None   # drop a pending clarification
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

    # 空白對話：置中歡迎語＋建議問題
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
                _render_answer(msg, lang)
            else:   # 使用者訊息、追問、錯誤訊息、舊版對話紀錄
                st.markdown(msg["content"])

    # ── 回答失敗時提供「重新產生」──
    _last = st.session_state.messages[-1] if st.session_state.messages else None
    if _last and _last.get("role") == "assistant" and _last.get("error") and _last.get("retry_prompt"):
        if st.button(t(lang, "btn_retry"), key="retry_btn"):
            st.session_state.btn_input = _last["retry_prompt"]
            st.rerun()

    # ── 「查看相似案例」按鈕（出現在最後一則 AI 回答之後；追問與超出範圍不提供）──
    _has_cases = bool(st.session_state.get("_pending_cases"))
    _last_is_answer = bool(_last) and _last.get("role") == "assistant" and _last.get("scope") == "IN"
    if _has_cases and _last_is_answer:
        if not st.session_state.get("_show_cases"):
            if st.button(t(lang, "btn_show_cases")):
                st.session_state["_show_cases"] = True
                st.rerun()
        else:
            _render_case_results(st.session_state["_pending_cases"], lang)

    prompt = st.chat_input(
        t(lang, "chat_input_busy") if _busy else t(lang, "chat_input_placeholder"), disabled=_busy
    )
    if st.session_state.btn_input:
        prompt = st.session_state.btn_input
        st.session_state.btn_input = None

    # 輸入檢查：空白一律擋；少於 2 字也擋，但追問中允許單字回答（如時數「4」）
    if prompt is not None and not _busy:
        prompt = prompt.strip()
        _in_followup = st.session_state.get("intent_ctx") is not None
        if not prompt or (len(prompt) < 2 and not _in_followup):
            st.toast(t(lang, "err_input_too_short"), icon="⚠️")
            prompt = None

    # 第一輪：記下問題、顯示在對話中，立刻 rerun 讓所有輸入元件變成 disabled
    if prompt and not _busy:
        st.session_state["_pending_cases"] = None
        st.session_state["_show_cases"] = False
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
    clarify = None
    with st.chat_message("assistant"):
        status = st.status(t(lang, "stage_retrieving"), expanded=False)
        try:
            # 不用 with status:——離開 with 會自動標成完成；這裡要等串流結束才標
            status.write(t(lang, "stage_retrieving_detail"))
            resp = _handle_prompt(prompt, persona, lang)
            if isinstance(resp, ClarifyReply):
                clarify = resp.questions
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
    # 追問（ClarifyReply）不是正式回答：不套回答版面、不附轉介
    scope = None
    if not failed and clarify is None:
        scope = "OUT" if str(resp).strip().startswith(OUT_OF_SCOPE_TEXT.strip()[:12]) else "IN"
    # 城市：這句沒提到就沿用這段對話較早提到的（例：「我在高雄…」→ 追問 →「直接回答」）
    city = detect_city(prompt) or next(
        (c for m in reversed(st.session_state.messages)
         if m.get("role") == "user" and (c := detect_city(str(m.get("content", ""))))), None)
    reply = {"role": "assistant", "content": str(resp), "error": failed,
             "retry_prompt": prompt if failed else None, "scope": scope, "city": city}
    if clarify is not None:
        reply["clarify"] = clarify
    st.session_state.messages.append(reply)

    if not st.session_state.current_chat_id:
        st.session_state.current_chat_id = str(uuid.uuid4())

    save_chat(st.session_state.username, st.session_state.current_chat_id, st.session_state.messages)


# ==========================================
# 7. 主程式 — 頁面路由
# ==========================================

# Pre-load index at startup so the spinner shows immediately instead of on first query.
# @st.cache_resource ensures this runs only once per process lifetime.
# The BM25 indexes are warmed here too: jieba-tokenising the case corpus
# takes ~20 s, which would otherwise land on the first user's first question.
# DEMO_MODE（沒有 .env）不預載：只看前台；切到 LLM 時第一次提問才載入。
_startup_backend = "chroma" if VECTOR_BACKEND == "chroma" else "numpy"
if not DEMO_MODE:
    _startup_backend = "numpy"
    _startup_res = _load_chroma_index() if VECTOR_BACKEND == "chroma" else None
    if _startup_res is not None:
        _startup_backend = "chroma"
        _, _, _, _lt, _lm, _ct, _cm = _startup_res
    else:
        if VECTOR_BACKEND == "chroma":
            st.warning("⚠️ Chroma 索引載入失敗（已嘗試重建），已自動退回 NumPy 路徑。詳情請查看終端機日誌。")
        _, _, _lt, _lm, _, _ct, _cm = _load_index()
    if HYBRID_SEARCH:
        _load_bm25("law", _startup_backend, _lt, _lm)
        _load_bm25("cases", _startup_backend, _ct, _cm)
    _penalty_index(_startup_backend, _lt, _lm)


inject_css()

if not st.session_state.logged_in:
    show_login_page()
elif st.session_state.page == "Landing":
    show_landing_page()
elif st.session_state.page == "Search":
    show_search_page()
else:
    show_chat_room()
