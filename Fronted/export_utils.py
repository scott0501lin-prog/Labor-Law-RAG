"""
對話匯出：Markdown／HTML／可列印成 PDF 的 HTML。

不依賴額外套件：內建一個只處理本系統回答會用到語法的小型 Markdown → HTML 轉換
（### 標題、- 清單、**粗體**、[連結](網址)、> 引用、--- 分隔線、段落）。

PDF：匯出一份開啟後自動跳出列印視窗的 HTML，讓使用者用瀏覽器「另存為 PDF」；
這樣中文字型由瀏覽器處理，不需要另外安裝 PDF 套件與中文字型。
"""
from __future__ import annotations

import html
import re
from datetime import datetime

_LINK = re.compile(r"\[([^\]]+)\]\(([^)\s]+)\)")
_BOLD = re.compile(r"\*\*(.+?)\*\*")
_ITALIC = re.compile(r"(?<![\w/])_(.+?)_(?![\w/])")


def _inline(text: str) -> str:
    out = html.escape(text, quote=False)
    out = _LINK.sub(lambda m: f'<a href="{html.escape(m.group(2))}">{m.group(1)}</a>', out)
    out = _BOLD.sub(r"<strong>\1</strong>", out)
    out = _ITALIC.sub(r"<em>\1</em>", out)
    return out


def md_to_html(md: str) -> str:
    lines, out, in_list, para = md.splitlines(), [], False, []

    def flush_para():
        if para:
            out.append("<p>" + "<br>".join(_inline(p) for p in para) + "</p>")
            para.clear()

    def close_list():
        nonlocal in_list
        if in_list:
            out.append("</ul>")
            in_list = False

    for raw in lines:
        line = raw.rstrip()
        s = line.strip()
        if not s:
            flush_para(); close_list(); continue
        m = re.match(r"^(#{1,6})\s+(.*)$", s)
        if m:
            flush_para(); close_list()
            lvl = len(m.group(1))
            out.append(f"<h{lvl}>{_inline(m.group(2))}</h{lvl}>")
        elif re.match(r"^(-{3,}|\*{3,})$", s):
            flush_para(); close_list(); out.append("<hr>")
        elif re.match(r"^[-*]\s+", s):
            flush_para()
            if not in_list:
                out.append("<ul>"); in_list = True
            out.append("<li>" + _inline(re.sub(r"^[-*]\s+", "", s)) + "</li>")
        elif s.startswith(">"):
            flush_para(); close_list()
            out.append("<blockquote>" + _inline(s.lstrip("> ").strip()) + "</blockquote>")
        else:
            close_list(); para.append(s)
    flush_para(); close_list()
    return "\n".join(out)


def build_markdown(title: str, messages: list[dict], labels: dict, extras) -> str:
    """messages：對話訊息；labels：使用者/AI 等已翻譯的標籤；extras(msg) → 該則回答要附加的 Markdown（引用提醒、轉介、免責）。"""
    parts = [f"# {title}", "", f"_{labels['exported_at']}：{datetime.now():%Y-%m-%d %H:%M}_", ""]
    for msg in messages:
        who = labels["user"] if msg["role"] == "user" else labels["assistant"]
        parts += [f"## {who}", "", msg.get("content", "").strip(), ""]
        if msg["role"] == "assistant":
            extra = extras(msg)
            if extra:
                parts += [extra, ""]
        parts += ["---", ""]
    return "\n".join(parts)


_CSS = """
body{font-family:'Noto Sans TC',-apple-system,'PingFang TC','Microsoft JhengHei',sans-serif;
     max-width:820px;margin:2rem auto;padding:0 1.2rem;color:#0d0d0d;line-height:1.75}
h1{font-size:1.5rem;border-bottom:1px solid #e5e5e5;padding-bottom:.4rem}
h2{font-size:1.15rem;margin-top:2rem;color:#1a3a28}
h3,h4{font-size:1.02rem;margin-bottom:.3rem}
a{color:#0b57d0} hr{border:none;border-top:1px solid #e5e5e5;margin:1.6rem 0}
blockquote{margin:.6rem 0;padding:.4rem .9rem;background:#f4f4f4;border-radius:8px}
em{color:#5d5d5d}
@media print{body{margin:0;max-width:none} a{color:#0d0d0d;text-decoration:none}}
"""


def build_html(title: str, md: str, auto_print: bool = False) -> str:
    script = "<script>window.addEventListener('load',()=>setTimeout(()=>window.print(),300));</script>" if auto_print else ""
    return (
        "<!doctype html><html lang='zh-Hant'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>"
        f"<title>{html.escape(title)}</title><style>{_CSS}</style></head><body>"
        f"{md_to_html(md)}{script}</body></html>"
    )


def safe_filename(title: str, ext: str) -> str:
    name = re.sub(r'[\\/:*?"<>|\s]+', "_", title).strip("_")[:40] or "chat"
    return f"{name}_{datetime.now():%Y%m%d-%H%M}.{ext}"
