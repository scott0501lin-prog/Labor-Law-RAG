"""
Choose the search page's similarity threshold (review item C5).

    python eval/search_threshold.py

Cosine similarity (bge-m3) between a query and a document = its best chunk.
  relevant   台北 FAQ test questions vs. the articles their official answers
             cite — a threshold above these would hide correct articles;
  unrelated  off-topic probes (weather, food, stocks …; written for this
             check, not a retrieval test set) — their best hit in each index
             should fall below the threshold so the page says 「找不到相關結果」.
Prints both distributions and the share kept/dropped at candidate thresholds.
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "Fronted"))
from hybrid_search import doc_key  # noqa: E402

EMB = os.path.join(ROOT, "backend", "embeddings")
UNRELATED = ["今天台北天氣如何", "推薦台北好吃的牛肉麵", "Python 迴圈怎麼寫", "台積電股票現在可以買嗎",
             "感冒喉嚨痛要吃什麼藥", "日本自由行行程怎麼排", "iPhone 和安卓手機哪個好",
             "籃球比賽的規則是什麼", "紅燒肉的做法", "最近有什麼好看的電影"]


def load(kind):
    emb = np.load(os.path.join(EMB, f"{kind}_embeddings_bgem3.npy")).astype(np.float32)
    with open(os.path.join(EMB, f"{kind}_docs_bgem3.json"), encoding="utf-8") as f:
        d = json.load(f)
    return emb, d["metas"]


def pct(xs, p):
    return float(np.percentile(xs, p)) if xs else float("nan")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("BAAI/bge-m3")
    law_emb, law_metas = load("law")
    case_emb, _ = load("cases")
    with open(os.path.join(ROOT, "eval", "taipei_faq_testset.json"), encoding="utf-8") as f:
        items = json.load(f)

    q = model.encode([x["question"] for x in items], normalize_embeddings=True)
    rel = []
    for n, it in enumerate(items):
        s = law_emb @ q[n]
        for e in it["expected"]:
            idx = [i for i, m in enumerate(law_metas)
                   if m.get("source") == e["law"] and m.get("article_no") == e["article_no"]]
            if idx:
                rel.append(float(s[idx].max()))
    u = model.encode(UNRELATED, normalize_embeddings=True)
    un_law = [float((law_emb @ v).max()) for v in u]
    un_case = [float((case_emb @ v).max()) for v in u]

    print(f"relevant (question vs cited article), n={len(rel)}: "
          f"min {min(rel):.3f}  p5 {pct(rel, 5):.3f}  p10 {pct(rel, 10):.3f}  median {pct(rel, 50):.3f}")
    print(f"unrelated best law hit,  n={len(u)}: max {max(un_law):.3f}  median {pct(un_law, 50):.3f}")
    print(f"unrelated best case hit, n={len(u)}: max {max(un_case):.3f}  median {pct(un_case, 50):.3f}")
    top5 = np.sort(q @ case_emb.T, 1)[:, -5]
    print(f"台北 questions, 5th-best case chunk: min {top5.min():.3f}  p5 {pct(list(top5), 5):.3f}  "
          f"median {pct(list(top5), 50):.3f}  (cases have no labels; any labor hit counts)")
    print("\nthreshold  relevant kept  unrelated blocked (law / case)  labor questions keeping 5 cases")
    for t in (0.35, 0.40, 0.42, 0.45, 0.48, 0.50, 0.55):
        kept = sum(x >= t for x in rel) / len(rel)
        print(f"  {t:.2f}      {kept:6.1%}        {sum(x < t for x in un_law)}/{len(u)}  /  {sum(x < t for x in un_case)}/{len(u)}"
              f"        {(top5 >= t).mean():.0%}")


if __name__ == "__main__":
    main()
