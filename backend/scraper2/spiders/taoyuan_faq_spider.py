"""
桃園市政府勞動局 常見問答爬蟲（全部分類，之後由 eval/build_city_testset.py 依引用條文篩選）
網址：https://lhrb.tycg.gov.tw/News.aspx?n=4879&sms=10402

與臺北市勞動局同一套網站系統（taipei_faq_spider.py）：依分類（_CSN）以 GET 翻頁，
以文章 id（s 參數）去重；內文在 .area-essay，題目在 h3。

執行：python backend/scraper2/spiders/taoyuan_faq_spider.py
輸出：backend/scraper2/data/taoyuan_faq_cases.json（格式同 taipei_faq_cases.json）
"""

import io, re, sys, json, time, random, logging, os
from urllib.parse import urljoin, urlparse, parse_qs

import requests
from bs4 import BeautifulSoup

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
                    datefmt="%H:%M:%S", stream=sys.stdout)
logger = logging.getLogger(__name__)

OUT_DIR  = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
OUT_FILE = os.path.join(OUT_DIR, "taoyuan_faq_cases.json")

BASE     = "https://lhrb.tycg.gov.tw"
LIST_URL = f"{BASE}/News.aspx?n=4879&sms=10402"
HEADERS  = {"User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                           "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"),
            "Accept-Language": "zh-TW,zh;q=0.9"}
DELAY_MIN, DELAY_MAX = 1.5, 3.0
PAGE_SIZE, MAX_PAGES = 200, 10
CATEGORIES = {
    "勞工法令諮詢": "843", "勞資爭議相關": "842", "勞工服務": "832", "外勞事務": "834",
    "就業服務及職業訓練": "3146", "職業工會相關": "855", "身障就業相關": "856", "COVID-19": "857",
}


def clean(t: str) -> str:
    return re.sub(r"\s+", " ", t or "").strip()


def fetch(s, url, retries=3):
    for i in range(retries):
        try:
            r = s.get(url, timeout=30)
            r.raise_for_status()
            r.encoding = "utf-8"
            return BeautifulSoup(r.text, "html.parser")
        except requests.RequestException as e:
            logger.warning(f"  請求失敗（{i + 1}/{retries}）：{e}")
            time.sleep(3 * (i + 1))
    return None


def item_id(url: str) -> str:
    return parse_qs(urlparse(url).query).get("s", [url])[0]


def roc_to_iso(raw: str) -> str:
    m = re.match(r"(\d{2,3})-(\d{1,2})-(\d{1,2})", raw or "")
    if not m:
        return raw or ""
    return f"{int(m.group(1)) + 1911:04d}-{int(m.group(2)):02d}-{int(m.group(3)):02d}"


def main():
    s = requests.Session()
    s.headers.update(HEADERS)
    found: dict[str, dict] = {}
    for cat, csn in CATEGORIES.items():
        ids = set()
        for page in range(1, MAX_PAGES + 1):
            soup = fetch(s, f"{LIST_URL}&_CSN={csn}&page={page}&PageSize={PAGE_SIZE}")
            time.sleep(random.uniform(DELAY_MIN, DELAY_MAX))
            if not soup:
                break
            new = 0
            for a in soup.select('a[href*="News_Content.aspx"][href*="n=4879"]'):
                url = urljoin(BASE + "/", a["href"])
                sid = item_id(url)
                if sid in ids:
                    continue
                ids.add(sid)
                new += 1
                found.setdefault(sid, {"url": url, "title": clean(a.get("title") or a.get_text()),
                                       "categories": []})["categories"].append(cat)
            if not new or new < PAGE_SIZE:
                break
        logger.info(f"{cat}: {len(ids)} 題")
    logger.info(f"不重複 {len(found)} 題，開始抓內文")

    out = []
    for n, (sid, it) in enumerate(found.items(), 1):
        soup = fetch(s, it["url"])
        time.sleep(random.uniform(DELAY_MIN, DELAY_MAX))
        if not soup:
            continue
        h3, essay = soup.select_one("h3"), soup.select_one(".area-essay")
        title = clean(h3.get_text()) if h3 else it["title"]
        content = essay.get_text("\n", strip=True) if essay else ""
        if len(content) < 10:
            logger.warning(f"  內文過短，略過：{title[:30]}")
            continue
        # 「上版日期」是單題的日期；頁尾的「更新日期」是整個網站的
        m = re.search(r"上版日期[：:]\s*(\d{2,4}-\d{1,2}-\d{1,2})", soup.get_text())
        out.append({"source": "桃園市政府勞動局", "source_type": "gov",
                    "category": f"常見問答-{it['categories'][0]}", "categories": it["categories"],
                    "title": title, "url": it["url"],
                    "date": roc_to_iso(m.group(1)) if m else "", "content": content})
        if n % 25 == 0:
            logger.info(f"  內文進度 {n}/{len(found)}")
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(OUT_FILE, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    logger.info(f"完成：{len(out)} 題 → {OUT_FILE}")


if __name__ == "__main__":
    main()
