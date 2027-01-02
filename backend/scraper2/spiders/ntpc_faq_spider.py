"""
新北市政府勞工局「勞動基準法常見問答集」爬蟲
網址：https://ilabor.ntpc.gov.tw/News/1095

問答以 PDF 提供，依主題分為 10 份（工資、加班費、工作時間……）與 1 份總彙整；
頁面內嵌的 JSON 列出檔案網址。只取 10 份主題檔（總彙整與其重複），
以 pdftotext（poppler，Git for Windows 內附）轉成文字後，依「Q：」「A：」切成一題一題。

執行：python backend/scraper2/spiders/ntpc_faq_spider.py
輸出：backend/scraper2/data/ntpc_faq_cases.json（格式同 taipei_faq_cases.json）
"""

import io, re, sys, json, time, logging, os, shutil, subprocess, tempfile

import requests

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
                    datefmt="%H:%M:%S", stream=sys.stdout)
logger = logging.getLogger(__name__)

OUT_DIR  = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
OUT_FILE = os.path.join(OUT_DIR, "ntpc_faq_cases.json")

PAGE_URL = "https://ilabor.ntpc.gov.tw/News/1095"
HEADERS  = {"User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                           "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"),
            "Accept-Language": "zh-TW,zh;q=0.9"}
_CJK = r"[\u3000-\u303f\u4e00-\u9fff\uff00-\uffef]"


def pdf_files(s: requests.Session) -> list[tuple[str, str]]:
    """[(pdf url, topic)] in page order, the 總彙整 file left out."""
    r = s.get(PAGE_URL, timeout=30)
    r.encoding = "utf-8"
    t = r.text.replace('\\"', '"')
    out = []
    for url, name in re.findall(r'"FileName":"(https://[^"]+\.pdf)","SrcFileName":"([^"]+)"', t):
        topic = re.sub(r"\.pdf$", "", name).split("-")[-1].strip()
        if "總彙整" in name or any(u == url for u, _ in out):
            continue
        out.append((url, topic))
    return out


def pdf_text(data: bytes) -> str:
    exe = shutil.which("pdftotext")
    if not exe:
        raise SystemExit("需要 pdftotext（poppler）：Git for Windows 內附於 mingw64/bin，或另行安裝")
    with tempfile.TemporaryDirectory() as d:
        src, dst = os.path.join(d, "in.pdf"), os.path.join(d, "out.txt")
        open(src, "wb").write(data)
        subprocess.run([exe, "-layout", "-enc", "UTF-8", src, dst], check=True)
        return open(dst, encoding="utf-8").read()


def _unwrap(block: str) -> str:
    """Join the PDF's wrapped lines; keep a break before numbered items."""
    lines = [l.strip() for l in block.splitlines()]
    lines = [l for l in lines if l and not re.fullmatch(r"\d{1,3}", l)]      # page numbers
    out = ""
    for l in lines:
        new_item = re.match(r"^(?:\d{1,2}[.、．]|[（(][一二三四五六七八九十\d]+[)）]|[一二三四五六七八九十]+、)", l)
        if out and not new_item and re.search(_CJK + r"$|[0-9A-Za-z，、；：]$", out):
            out += l
        else:
            out += ("\n" if out else "") + l
    return out.strip()


def parse(text: str) -> list[tuple[str, str]]:
    """[(question, answer)] from one PDF's text."""
    text = text.replace("\f", "\n")
    parts = re.split(r"(?m)^\s*Q\s*[：:]", text)[1:]
    out = []
    for p in parts:
        m = re.search(r"(?m)^\s*A\s*[：:]", p)
        if not m:
            continue
        q, a = _unwrap(p[:m.start()]), _unwrap(p[m.end():])
        a = re.sub(r"\n?【[^】]{1,10}】\s*$", "", a).strip()        # next topic's heading
        if q and len(a) >= 10:
            out.append((q.replace("\n", ""), a))
    return out


def main():
    s = requests.Session()
    s.headers.update(HEADERS)
    files = pdf_files(s)
    logger.info(f"主題檔 {len(files)} 份")
    out, seen = [], set()
    for url, topic in files:
        text = pdf_text(s.get(url, timeout=60).content)
        qa = parse(text)
        logger.info(f"  {topic}: {len(qa)} 題")
        for q, a in qa:
            if q in seen:
                continue
            seen.add(q)
            out.append({"source": "新北市政府勞工局", "source_type": "gov",
                        "category": f"常見問答-{topic}", "categories": [topic],
                        "title": q, "url": PAGE_URL, "file": url, "date": "", "content": a})
        time.sleep(1.5)
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(OUT_FILE, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    logger.info(f"完成：{len(out)} 題 → {OUT_FILE}")


if __name__ == "__main__":
    main()
