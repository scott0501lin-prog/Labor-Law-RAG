"""
Build a second test set from the other special municipalities' labor-bureau
FAQs (新北、桃園、臺中、臺南、高雄), the same way as eval/build_taipei_testset.py:
question = FAQ title, expected articles = the statutes the official answer
cites, questions that cite an article themselves are skipped.

These FAQs are not in the case index, but many copy 勞動部 Q&A or 函釋 that
are. A question whose official answer is largely contained in a case the
system can retrieve (or, for a case asking the same question, 40% of it) is
dropped: the system would find the answer itself and the score would mean
little. Near-duplicates across cities are kept once.

Usage:  python eval/build_city_testset.py
Output: eval/city_faq_testset.json
"""
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "eval"))
sys.path.insert(0, os.path.join(ROOT, "Fronted"))
from build_taipei_testset import LAW_FILES, LAB, RUL, S2, _KNOWN, _NUM, _OTHER  # noqa: E402
from hybrid_search import cn_to_int  # noqa: E402

OUT = os.path.join(ROOT, "eval", "city_faq_testset.json")
CITIES = [("ntpc", "ntpc_faq_cases.json"), ("taoyuan", "taoyuan_faq_cases.json"),
          ("taichung", "taichung_faq_cases.json"), ("tainan", "tainan_faq_cases.json"),
          ("kaohsiung", "kaohsiung_faq_cases.json")]
# What the case index holds (backend/build_index.py): FAQs, 函釋, derived notes.
CASE_FILES = [os.path.join(S2, f) for f in ("taipei_faq_cases.json", "mol_faq_cases.json",
                                           "mol_fint_cases.json")] + \
             [os.path.join(ROOT, "backend", "data", "derived_interpretations.json")]
LEAK = 0.6          # share of the answer's 4-grams found in one case
LEAK_SAME_Q = 0.4   # ... when the case asks the same question (title overlap >= SAME_Q)
SAME_Q = 0.6
DUP = 0.7           # share of 4-grams shared with an earlier test question


def _norm(t: str) -> str:
    return re.sub(r"[\W_a-zA-Z]+", "", t or "")


def grams(t: str, n: int = 4) -> set[str]:
    t = _norm(t)
    return {t[i:i + n] for i in range(len(t) - n + 1)}


# Unlike Taipei's FAQs (all 勞基法 topics), these cite 職安法, 就業服務法 and
# others: 「本法」 is the answer's main law, 「同法」 the law named last, a 施行細則 belongs to it,
# and any other law-like name right before an article (…法第、…辦法第) closes the current law.
_CONTEXTUAL = {"本法", "同法", "該法", "本條例", "同條例", "該條例", "本規則", "同規則", "該規則"}
_RULES = {"本法施行細則", "同法施行細則", "其施行細則", "施行細則"}
_NAMED = {n: law for n, law in _KNOWN if n not in _CONTEXTUAL | _RULES}
# A law-like name only when an article number follows (「發放標準」「計算方法」 are words).
_OTHER_NAMES = sorted(_OTHER + ["職安法", "就服法", "就保法", "性工法", "勞檢法"], key=len, reverse=True)
_GENERIC = r"[\u4e00-\u9fff]{2,14}?(?:施行細則|條例|辦法|準則|規則|要點|標準|法)(?=[」》〉]?\s*第\s*[0-9０-９一二三四五六七八九十百])"
_CITE = re.compile(
    "(?P<law>" + "|".join(map(re.escape, sorted(_NAMED, key=len, reverse=True))) + ")"
    + "|(?P<ctx>" + "|".join(map(re.escape, sorted(_CONTEXTUAL | _RULES, key=len, reverse=True))) + ")"
    + "|(?P<other>" + "|".join(map(re.escape, _OTHER_NAMES)) + ")"
    + rf"|(?P<art>第\s*(?P<n>{_NUM})\s*(?:[-－]\s*(?P<s1>{_NUM})\s*)?條(?:\s*之\s*(?P<s2>{_NUM}))?)"
    + f"|(?P<generic>{_GENERIC})")


def _walk(text: str):
    """Yield (law or 'OTHER', article_no) for each article citation.
    「本法」「本條例」 mean the answer's main law (the first one named), 「同法」
    「該法」 the one named last; inside a quoted statute (「…」) they are left alone."""
    cur = main = None
    for m in _CITE.finditer(text):
        quoted = text.count("「", 0, m.start()) > text.count("」", 0, m.start())
        name = m.group("ctx") or m.group("generic") or ""
        ctx = next((c for c in sorted(_CONTEXTUAL | _RULES, key=len, reverse=True) if name.endswith(c)), None)
        known = [n for n in _NAMED if name.endswith(n)] if m.group("generic") else []
        if m.group("law") or known:
            cur = _NAMED[m.group("law") or max(known, key=len)]
            main = main or cur
        elif m.group("other") or any(o in name for o in _OTHER_NAMES):
            cur = "OTHER"
            main = main or cur
        elif ctx:
            if quoted:
                continue
            base = main if ctx.startswith("本") else cur
            cur = (RUL if base in (LAB, RUL) else "OTHER" if base else None) if ctx in _RULES else base
        elif m.group("generic"):
            cur = "OTHER"
            main = main or cur
        elif cur:
            n = cn_to_int(m.group("n"))
            sub = m.group("s1") or m.group("s2")
            if n is not None:
                yield cur, f"第 {n}-{cn_to_int(sub)} 條" if sub else f"第 {n} 條"


def extract_citations(text: str) -> list[tuple[str, str]]:
    out = []
    for c in _walk(text):
        if c[0] != "OTHER" and c not in out:
            out.append(c)
    return out


def other_law_share(text: str) -> float:
    """Share of the answer's article citations that belong to laws outside the
    database (職安法, 就服法, 性平法 ...): such a question is out of scope."""
    laws = [law for law, _ in _walk(text)]
    return laws.count("OTHER") / len(laws) if laws else 0.0


def load(path):
    with open(path, encoding="utf-8-sig") as f:
        return json.load(f)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    corpus = set()
    for fn in LAW_FILES:
        corpus |= {(x["source"], x["article_no"]) for x in load(os.path.join(S2, fn + ".json"))}
    cases = []
    for p in CASE_FILES:
        if os.path.exists(p):
            for c in load(p):
                text = f"{c.get('title', '')}\n{c.get('content', '')}\n{c.get('summary', '')}"
                cases.append((os.path.basename(p), c.get("title", ""), grams(text), grams(c.get("title", ""))))

    items, kept_grams, report = [], [], []
    for city, fn in CITIES:
        path = os.path.join(S2, fn)
        if not os.path.exists(path):
            print(f"missing {fn}: run backend/scraper2/spiders/{city}_faq_spider.py")
            continue
        faqs = load(path)
        n = {"self_cite": 0, "no_cite": 0, "leak": 0, "dup": 0, "scope": 0, "bundle": 0}
        for i, x in enumerate(faqs):
            if re.search(r"Q\s*[&＆]\s*A", x["title"]):      # a bundle of many questions
                n["bundle"] += 1
                continue
            if extract_citations(x["title"]):
                n["self_cite"] += 1
                continue
            valid = [c for c in extract_citations(x["content"]) if c in corpus]
            if not valid:
                n["no_cite"] += 1
                continue
            if other_law_share(x["content"]) > 0.5:
                n["scope"] += 1
                report.append(f"  scope {city}: {x['title'][:40]}")
                continue
            g, tg = grams(x["content"]), grams(x["title"])
            if not g:
                continue
            best = (0, "", "")
            for src, t, cg, ctg in cases:
                share = len(g & cg) / len(g)
                same_q = bool(tg) and len(tg & ctg) / len(tg) >= SAME_Q
                if share >= LEAK or (same_q and share >= LEAK_SAME_Q):
                    best = max(best, (share, src, t))
            if best[0]:
                n["leak"] += 1
                report.append(f"  leak {best[0]:.2f} {city}: {x['title'][:30]} ← {best[1]} {best[2][:30]}")
                continue
            if any(len(g & kg) / min(len(g), len(kg)) >= DUP for kg in kept_grams):
                n["dup"] += 1
                continue
            kept_grams.append(g)
            items.append({
                "id": f"{city}_faq_{i}", "source": x.get("source", city),
                "question": x["title"].strip(), "category": x.get("category", ""),
                "expected": [{"law": l, "article_no": a} for l, a in valid],
                "answer": x["content"].strip(), "url": x.get("url", ""), "date": x.get("date", ""),
            })
        kept = sum(1 for it in items if it["id"].startswith(city))
        print(f"{city}: {len(faqs)} FAQs → {kept} test items  "
              f"(question cites an article {n['self_cite']}, no usable citation {n['no_cite']}, "
              f"answer found in the case index {n['leak']}, duplicate {n['dup']}, "
              f"mainly other laws {n['scope']}, Q&A bundle {n['bundle']})")

    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(items, f, ensure_ascii=False, indent=1)
    by_law = {}
    for x in items:
        for e in x["expected"]:
            by_law[e["law"]] = by_law.get(e["law"], 0) + 1
    print(f"total {len(items)} items, by law: {by_law}")
    if report:
        print("dropped:")
        print("\n".join(report))
    print(f"written: {OUT}")


if __name__ == "__main__":
    main()
