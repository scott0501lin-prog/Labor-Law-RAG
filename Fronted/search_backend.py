"""
法條與案例查詢（覆核書第三節 C1～C6）— 暫行版搜尋函式

⚠️ 這是前端先做畫面用的「關鍵字版」實作，之後由後端換成正式版：
    C3 問題向量化（BGE-M3）＋ C4 向量檢索與關鍵字比對合併去重 ＋ C5 相似度門檻。
後端只要維持 search() 的參數與回傳格式，前端不用改。

search(query, scope="all", k=5) -> list[dict]，每筆：
    {
      "kind":    "law" | "case",
      "ctype":   "law" | "judgment" | "interpretation" | "qa" | "local",   # 前端類別標籤
      "title":   "勞動基準法 第 24 條" 或 判決／函釋標題,
      "article": "24"（法條才有，否則 ""）,
      "source":  "勞動基準法" / "司法院" / "勞動部" …,
      "date":    "2025-08-13" 或 "",
      "url":     原文連結或 "",
      "content": 全文,
      "score":   0~1,
      "exact":   True 表示條號精準命中（C2），排最前面,
    }
"""
from __future__ import annotations

import json
import os
import re
from functools import lru_cache

_DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "backend", "scraper2", "data")
# 2026-12 整合：改讀 scraper2 的 6 部法規與案例（舊的 backend/data 檔案與性別平等工作法已移除）。
# 本模組只供 Demo 模式（網路搜尋＋本機法條比對）使用；正式查詢頁為 search_core.py。
_LAW_FILES = ["labor_standards_act.json", "labor_standards_rules.json", "labor_pension_act.json",
              "occupational_accident_act.json", "minimum_wage_act.json", "leave_rules.json"]
_CASE_FILES = {
    "judicial_cases.json": "judgment",
    "mol_fint_cases.json": "interpretation",
    "mol_faq_cases.json": "qa",
    "taipei_faq_cases.json": "local",
}
# 全國法規資料庫 pcode（與 backend/scraper2/spiders/law_spider.py 相同）
_PCODE = {"勞動基準法": "N0030001", "勞動基準法施行細則": "N0030002", "勞工退休金條例": "N0030020",
          "勞工職業災害保險及保護法": "N0050031", "最低工資法": "N0030028", "勞工請假規則": "N0030006"}
_LAW_URL = {law: "https://law.moj.gov.tw/LawClass/LawSingle.aspx?pcode=" + code + "&flno={n}"
            for law, code in _PCODE.items()}
_ART_RE = re.compile(r"第\s*(\d+)(?:\s*[-－之]\s*(\d+))?\s*條|^\s*(\d+)(?:\s*[-－之]\s*(\d+))?\s*$")
_LAW_HINT = [("施行細則", "勞動基準法施行細則"), ("勞退", "勞工退休金條例"), ("退休金條例", "勞工退休金條例"),
             ("職災保險", "勞工職業災害保險及保護法"), ("最低工資", "最低工資法"), ("請假規則", "勞工請假規則")]


def _jload(fn: str) -> list:
    path = os.path.join(_DATA, fn)
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _norm_art(raw: str) -> str:
    return raw.replace("第", "").replace("條", "").replace(" ", "")


@lru_cache(maxsize=1)
def _docs() -> tuple[list[dict], list[dict]]:
    laws, cases = [], []
    for fn in _LAW_FILES:
        for it in _jload(fn):
            art = _norm_art(it.get("article_no", ""))
            src = it.get("source", "")
            text = re.sub(r"^【[^】]*】\s*", "", it.get("text", "")).strip()
            url_tpl = _LAW_URL.get(src)
            laws.append({
                "kind": "law", "ctype": "law", "title": f"{src} 第 {art} 條", "article": art,
                "source": src, "date": "", "content": text,
                "url": url_tpl.format(n=art) if url_tpl else "",
            })
    for fn, ctype in _CASE_FILES.items():
        for it in _jload(fn):
            content = (it.get("content") or "").strip()
            if not content:
                continue
            cases.append({
                "kind": "case", "ctype": ctype, "title": (it.get("title") or "").strip(), "article": "",
                "source": it.get("source", "") + (f"（{it['category']}）" if it.get("category") else ""),
                "date": it.get("date", "") or "", "url": it.get("url", "") or "", "content": content,
            })
    return laws, cases


def _grams(s: str) -> set[str]:
    s = re.sub(r"\s+", "", s)
    return {s[i:i + 2] for i in range(len(s) - 1)} or ({s} if s else set())


def _score(query: str, doc: dict) -> float:
    q = _grams(query)
    if not q:
        return 0.0
    title, body = doc["title"], doc["content"][:1500]
    body_hit = sum(1 for g in q if g in body) / len(q)
    title_hit = sum(1 for g in q if g in title) / len(q)
    q_flat = re.sub(r"\s+", "", query)
    # 完整詞出現：標題 > 開頭 300 字 > 內文；長文較易巧合命中，所以內文完整出現的加分較少
    phrase = 0.3 if q_flat in title else 0.2 if q_flat in body[:300] else 0.1 if q_flat in body else 0.0
    return min(1.0, body_hit * 0.4 + title_hit * 0.3 + phrase)


def _exact_articles(query: str, laws: list[dict]) -> list[dict]:
    """C2：輸入含「第 N 條」或純數字時，直接取出該條文。"""
    m = _ART_RE.search(query)
    if not m:
        return []
    main = m.group(1) or m.group(3)
    sub = m.group(2) or m.group(4)
    art = f"{main}-{sub}" if sub else main
    law = next((full for kw, full in _LAW_HINT if kw in query), "勞動基準法")
    return [dict(d, score=1.0, exact=True) for d in laws if d["source"] == law and d["article"] == art]


def search(query: str, scope: str = "all", k: int = 5, min_score: float = 0.35) -> list[dict]:
    """scope: "all" | "law" | "case"。min_score 為暫定門檻（C5 數值待後端以測試集決定）。"""
    query = (query or "").strip()
    if not query:
        return []
    laws, cases = _docs()
    exact = _exact_articles(query, laws) if scope in ("all", "law") else []
    pool = (laws if scope in ("all", "law") else []) + (cases if scope in ("all", "case") else [])
    exact_keys = {(d["source"], d["article"]) for d in exact}
    scored = []
    for d in pool:
        if d["kind"] == "law" and (d["source"], d["article"]) in exact_keys:
            continue
        s = _score(query, d)
        if s >= min_score:
            scored.append(dict(d, score=round(s, 2), exact=False))
    scored.sort(key=lambda d: -d["score"])
    return (exact + scored)[:k]


if __name__ == "__main__":
    for q, sc in [("第 24 條", "all"), ("資遣費", "case"), ("休息日加班", "all"), ("施行細則第20-1條", "law"), ("xyzxyz", "all")]:
        r = search(q, sc, 5)
        print(f"\n== {q} [{sc}] → {len(r)} 筆")
        for d in r:
            print(f"  {'★' if d['exact'] else ' '} {d['score']:.2f} {d['ctype']:<14} {d['title'][:40]}")


# ──────────────────────────────────────────────────────────────────────────────
# 網路搜尋（免費，不需金鑰）：DuckDuckGo，限定政府網站
# 需要套件 ddgs（requirements.txt 已列）；沒裝或被限流時 raise，由前端退回本機搜尋。
# 注意：這是非官方介面，可能被限流或改版失效；正式上線建議改用有官方 API 的服務。
# ──────────────────────────────────────────────────────────────────────────────
WEB_SITES = {
    "law":  ["law.moj.gov.tw"],
    "case": ["judicial.gov.tw", "mol.gov.tw"],
    "all":  ["law.moj.gov.tw", "mol.gov.tw", "judicial.gov.tw"],
}


# ddgs 可用的一般搜尋引擎（排除 wikipedia）；任一個有結果即可
_WEB_BACKENDS = "google, bing, brave, duckduckgo, yahoo"


def web_search(query: str, scope: str = "all", k: int = 5) -> list[dict]:
    """回傳格式同 search()；ctype = "web"，content 為搜尋摘要，score 為 None。"""
    from ddgs import DDGS  # 延遲匯入：沒裝套件時只有這個功能不能用

    query = (query or "").strip()
    if not query:
        return []
    sites = WEB_SITES.get(scope, WEB_SITES["all"])
    per_site = max(2, -(-k // len(sites)))  # 每個網站取的筆數（無條件進位）
    buckets, errors = [], []
    with DDGS() as ddgs:
        for site in sites:
            # 排除 ddgs 內建的維基百科後端：它會依 region 組出不存在的網址（tzh／wt.wikipedia.org）而整批失敗。
            # 免費介面結果不穩定，每個網站失敗時重試一次；仍失敗就跳過，不影響其他網站。
            hits = []
            for _attempt in range(2):
                try:
                    hits = ddgs.text(f"{query} site:{site}", region="tw-tzh", backend=_WEB_BACKENDS,
                                     max_results=per_site) or []
                    break
                except Exception as e:
                    errors.append(e)
            buckets.append([(site, h) for h in hits])
    if errors and not any(buckets):
        # 只是「搜不到」→ 回傳空清單（前端顯示找不到結果）；網路錯誤、被限流才往外拋
        if all("No results" in str(e) for e in errors):
            return []
        raise errors[0]
    # 各網站輪流取，避免單一網站佔滿
    out, seen = [], set()
    for i in range(per_site):
        for b in buckets:
            if i < len(b):
                site, h = b[i]
                url = h.get("href") or h.get("url") or ""
                if not url or url in seen:
                    continue
                seen.add(url)
                out.append({
                    "kind": "web", "ctype": "web", "title": (h.get("title") or url).strip(),
                    "article": "", "source": site, "date": "", "url": url,
                    "content": (h.get("body") or "").strip(), "score": None, "exact": False,
                })
    return out[:k]


# ──────────────────────────────────────────────────────────────────────────────
# 口語問句 → 搜尋關鍵字（Demo 網路搜尋用；不呼叫 LLM）
# 例：「被老闆壓榨，我在高雄，怎麼辦」→ 主查詢「雇主 超時工作 積欠工資」、城市「kaohsiung」
# ──────────────────────────────────────────────────────────────────────────────
# 口語詞 → 勞動法常用詞（可一對多）。新增時只要加在這裡。
COLLOQUIAL_TERMS = {
    "壓榨": ["超時工作", "積欠工資"], "剝削": ["超時工作", "積欠工資"], "血汗": ["超時工作", "加班費"],
    "老闆": ["雇主"], "公司": ["雇主"], "主管": ["雇主"],
    "炒魷魚": ["解僱"], "開除": ["解僱"], "被炒": ["解僱"], "裁員": ["資遣"], "辭退": ["解僱"], "叫我走": ["解僱"],
    "欠薪": ["積欠工資"], "不給錢": ["積欠工資"], "拖薪": ["積欠工資"], "沒發薪": ["積欠工資"], "薪水沒給": ["積欠工資"],
    "扣薪": ["工資", "扣款"], "扣錢": ["工資", "扣款"], "減薪": ["減薪", "勞動條件"],
    "加班": ["加班費", "延長工時"], "做到很晚": ["延長工時", "加班費"], "沒休息": ["休息時間", "例假"],
    "放假": ["例假", "休息日"], "休假": ["特別休假"], "特休": ["特別休假"], "年假": ["特別休假"],
    "受傷": ["職業災害", "補償"], "工傷": ["職業災害"], "職災": ["職業災害"],
    "離職": ["終止勞動契約"], "不想做": ["終止勞動契約"], "辭職": ["終止勞動契約"],
    "最低薪": ["基本工資"], "時薪": ["基本工資", "工資"], "勞保": ["勞工保險"], "退休": ["退休金"],
    "試用期": ["試用期", "解僱"], "調職": ["調動"], "責任制": ["責任制", "工作時間"],
}
_GENERIC_TERMS = {"雇主", "工資", "扣款", "補償"}
# 搜尋時去掉的口語／語氣詞
_FILLERS = ["請問", "我想問", "想問", "怎麼辦", "怎麼處理", "該怎麼", "怎麼", "可以嗎", "是不是", "有沒有",
            "嗎", "呢", "啊", "吧", "喔", "耶", "我在", "我是", "我被", "我", "被", "的", "了", "一直", "都", "很", "超"]
# 城市關鍵字 → 轉介代碼（REFERRAL_CONTACTS 的 id）
CITY_KEYWORDS = {
    "tpe": ["台北市", "臺北市", "台北", "臺北", "北市"], "ntpc": ["新北市", "新北"], "kaohsiung": ["高雄市", "高雄"],
    "taichung": ["台中市", "臺中市", "台中", "臺中"], "taoyuan": ["桃園市", "桃園"],
}


def detect_city(text: str) -> str | None:
    """回傳問句中提到的城市代碼（例 "kaohsiung"）；沒有則 None。新北要先比，避免被「北市」誤判。"""
    for cid in ["ntpc"] + [c for c in CITY_KEYWORDS if c != "ntpc"]:
        if any(k in text for k in CITY_KEYWORDS[cid]):
            return cid
    return None


def rewrite_query(text: str) -> tuple[str, list[str]]:
    """口語問句 → (主查詢字串, 備用關鍵字清單)。

    主查詢：對應到的法律用詞（去重、保留順序）＋去掉口語詞與地名後剩下的字。
    備用：每個法律用詞單獨一組，主查詢搜不到時逐一嘗試。
    """
    terms: list[str] = []
    for k, vs in COLLOQUIAL_TERMS.items():
        if k in text:
            terms += [v for v in vs if v not in terms]
    rest = text
    # 長的先換掉（「台北市」要比「台北」先處理，才不會剩下「市」）
    for k in sorted(list(COLLOQUIAL_TERMS) + [w for ws in CITY_KEYWORDS.values() for w in ws], key=len, reverse=True):
        rest = rest.replace(k, " ")
    for f in sorted(_FILLERS, key=len, reverse=True):
        rest = rest.replace(f, " ")
    rest = re.sub(r"[，,。！!？?、；;：:\s]+", " ", rest).strip()
    words = [w for w in rest.split() if len(w) >= 2 and w not in terms]
    main = " ".join(terms + words) or text.strip()
    # 「雇主」「工資」這種泛用詞單獨搜沒有意義，不當備用關鍵字
    fallbacks = [t for t in terms if t not in _GENERIC_TERMS]
    return main, fallbacks


def web_search_smart(text: str, scope: str = "all", k: int = 5) -> tuple[list[dict], str]:
    """先用改寫後的主查詢搜；沒結果再依序試備用關鍵字。回傳 (結果, 實際使用的查詢字串)。"""
    main, fallbacks = rewrite_query(text)
    tried = [main] + [f for f in fallbacks if f != main] + ([text] if text.strip() != main else [])
    for q in tried:
        hits = web_search(q, scope, k)
        if hits:
            return hits, q
    return [], main


if __name__ == "__main__" and os.getenv("REWRITE_DEMO"):
    for q in ["被老闆壓榨，我在高雄，怎麼辦", "公司一直欠薪怎麼辦", "我在新北做到很晚都沒加班費", "特休怎麼算"]:
        print(q, "→", rewrite_query(q), detect_city(q))
