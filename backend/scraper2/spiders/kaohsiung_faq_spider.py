"""
高雄市政府 1999 線上即時服務平台「常見問題 FAQ」爬蟲（只取「勞工」類）
網址：https://soweb.kcg.gov.tw/#/faq/1

網頁是 Angular 單頁應用，問答由同一網站的 API 提供：
  1. GET  /webapi/api/SessionToken           → SessionId、Token
  2. PUT  /webapi/api/FaqQry/Query           → 該類全部題目（kind "12" = 勞工）
  3. GET  /webapi/api/faqqry/{OrganNo}?seqNo= → 單題的問題與回覆

執行：python backend/scraper2/spiders/kaohsiung_faq_spider.py
輸出：backend/scraper2/data/kaohsiung_faq_cases.json（格式同 taipei_faq_cases.json）
"""

import io, sys, json, time, random, logging, os

import requests

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
                    datefmt="%H:%M:%S", stream=sys.stdout)
logger = logging.getLogger(__name__)

OUT_DIR  = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
OUT_FILE = os.path.join(OUT_DIR, "kaohsiung_faq_cases.json")

API      = "https://soweb.kcg.gov.tw/webapi/api/"
PAGE_URL = "https://soweb.kcg.gov.tw/#/faq/1"
KIND     = "12"          # 勞工
HEADERS  = {"User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                           "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"),
            "Accept-Language": "zh-TW,zh;q=0.9"}
DELAY_MIN, DELAY_MAX = 1.0, 2.0


def _date(s: str) -> str:
    s = (s or "").strip()
    return f"{s[:4]}-{s[4:6]}-{s[6:8]}" if len(s) == 8 and s.isdigit() else s


def main():
    s = requests.Session()
    s.headers.update(HEADERS)
    tok = s.get(API + "SessionToken", timeout=30).json()
    items = s.put(API + "FaqQry/Query", json={"id": "", "kind": KIND, "ssnId": tok["SessionId"],
                                              "token": tok["Token"]}, timeout=60).json()
    logger.info(f"勞工類共 {len(items)} 題")
    out, seen = [], set()
    for n, it in enumerate(items, 1):
        key = (it["OrganNo"], it["SeqNo"])
        if key in seen:
            continue
        seen.add(key)
        url = f"{API}faqqry/{it['OrganNo']}?seqNo={it['SeqNo']}&updFlag=R"
        try:
            d = s.get(url, timeout=30).json()
        except Exception as e:
            logger.warning(f"[{n}] 讀取失敗 {key}: {e!r}")
            continue
        title = (d.get("IssueContent") or it.get("CaseContent") or "").strip()
        content = (d.get("ReplyContent") or "").replace("\r\n", "\n").strip()
        if not title or not content:
            continue
        out.append({"source": "高雄市政府勞工局", "source_type": "gov",
                    "category": f"常見問答-{d.get('IssueKind') or '勞工'}",
                    "categories": [d.get("IssueKind") or "勞工"],
                    "title": title, "url": f"{PAGE_URL}?organ={it['OrganNo']}&seqNo={it['SeqNo']}",
                    "date": _date(d.get("ReviseDate") or d.get("PostDate")),
                    "organ": d.get("ReplyOrganName") or it.get("OrganName"),
                    "content": content})
        if n % 25 == 0:
            logger.info(f"  {n}/{len(items)}")
        time.sleep(random.uniform(DELAY_MIN, DELAY_MAX))
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(OUT_FILE, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    logger.info(f"完成：{len(out)} 題 → {OUT_FILE}")


if __name__ == "__main__":
    main()
