"""
臺中市政府勞工局 常見問答爬蟲：「勞工常見問答」與「企業常見問答」
網址：https://www.labor.taichung.gov.tw/1304137/Lpsimplelist（勞工）
      https://www.labor.taichung.gov.tw/1238443/Lpsimplelist（企業）

列表每頁 30 題，以 Page 參數翻頁；單題頁面（/{id}/post）的內文在 cpArticle 區塊，
「市府分類」之前為答案。同一題出現在兩個列表時只留一筆，categories 列出兩者。

執行：python backend/scraper2/spiders/taichung_faq_spider.py
輸出：backend/scraper2/data/taichung_faq_cases.json（格式同 taipei_faq_cases.json）
"""

import io, re, sys, json, time, random, logging, os, html

import requests

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
                    datefmt="%H:%M:%S", stream=sys.stdout)
logger = logging.getLogger(__name__)

OUT_DIR  = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
OUT_FILE = os.path.join(OUT_DIR, "taichung_faq_cases.json")

BASE  = "https://www.labor.taichung.gov.tw"
LISTS = {"勞工常見問答": "1304137", "企業常見問答": "1238443"}
HEADERS = {"User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                          "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"),
           "Accept-Language": "zh-TW,zh;q=0.9"}
DELAY_MIN, DELAY_MAX = 1.5, 3.0
MAX_PAGES = 20


def _text(fragment: str) -> str:
    fragment = re.sub(r"<(script|style)\b.*?</\1>", "", fragment, flags=re.S | re.I)
    fragment = re.sub(r"<br\s*/?>|</p>|</div>|</li>|</tr>", "\n", fragment, flags=re.I)
    t = html.unescape(re.sub(r"<[^>]+>", "", fragment)).replace("\xa0", " ")
    lines = [re.sub(r"[ \t\u3000]+", " ", l).strip() for l in t.splitlines()]
    return "\n".join(l for l in lines if l)


def list_items(s: requests.Session, node: str) -> list[tuple[str, str]]:
    """[(post path, title)] of one list, all pages."""
    out, seen = [], set()
    for page in range(1, MAX_PAGES + 1):
        t = s.get(f"{BASE}/{node}/Lpsimplelist?Page={page}", timeout=30).text
        total = re.search(r"共\s*(?:<[^>]*>\s*)*(\d+)\s*(?:<[^>]*>\s*)*筆", t)
        new = 0
        for path, label in re.findall(r'<a[^>]+href="(/\d{6,8}/post)"[^>]*>(.*?)</a>', t, re.S):
            if path not in seen:
                seen.add(path)
                out.append((path, _text(label)))
                new += 1
        time.sleep(random.uniform(DELAY_MIN, DELAY_MAX))
        if not new or (total and len(out) >= int(total.group(1))):
            break
    return out


def parse_post(t: str) -> tuple[str, str, str]:
    """(title, answer, date) of a /{id}/post page."""
    i = t.find('class="cpArticle"')
    if i < 0:
        return "", "", ""
    body = t[t.find(">", i) + 1:]
    end = body.find("市府分類")
    body = _text(body[:end] if end > 0 else body)
    title_m = re.search(r"<h2[^>]*>(.*?)</h2>", t[:i][-3000:] + t[i:i + 3000], re.S)
    title = _text(title_m.group(1)) if title_m else ""
    if title and body.startswith(title):
        body = body[len(title):].strip()
    # 114\n年\n12\n月 → 114年12月
    body = re.sub(r"(\d)\n(年|月|日)\n?", r"\1\2", body)
    body = re.sub(r"(年|月)\n(\d)", r"\1\2", body)
    date = re.search(r"最後異動日期：\s*(?:<[^>]*>\s*)*(\d{4}-\d{2}-\d{2})", t) or \
        re.search(r"發布日期：\s*(?:<[^>]*>\s*)*(\d{4}-\d{2}-\d{2})", t)
    return title, body, date.group(1) if date else ""


def main():
    s = requests.Session()
    s.headers.update(HEADERS)
    by_path: dict[str, dict] = {}
    for cat, node in LISTS.items():
        items = list_items(s, node)
        logger.info(f"{cat}: {len(items)} 題")
        for path, label in items:
            if path in by_path:
                by_path[path]["categories"].append(cat)
                continue
            url = BASE + path
            try:
                t = s.get(url, timeout=30).text
            except Exception as e:
                logger.warning(f"讀取失敗 {url}: {e!r}")
                continue
            title, content, date = parse_post(t)
            title = title or label
            if not content:
                logger.warning(f"沒有內文：{url} {label}")
                continue
            by_path[path] = {"source": "臺中市政府勞工局", "source_type": "gov",
                             "category": f"常見問答-{cat}", "categories": [cat],
                             "title": title, "url": url, "date": date, "content": content}
            time.sleep(random.uniform(DELAY_MIN, DELAY_MAX))
    out = list(by_path.values())
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(OUT_FILE, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    logger.info(f"完成：{len(out)} 題 → {OUT_FILE}")


if __name__ == "__main__":
    main()
