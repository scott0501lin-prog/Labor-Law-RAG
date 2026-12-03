"""
Law and case search page (review items C1–C6), retrieval part.

  C2  an article number in the query (「第 24 條」, 「勞基法 32-1 條」) pins that
      article to the top;
  C3  the query is encoded with the same bge-m3 model as the chat;
  C4  vector search and BM25 keyword search are fused with RRF, per corpus;
  C5  documents whose best chunk is below a cosine-similarity threshold are
      dropped. Chosen with eval/search_threshold.py: laws 0.45 keeps 98.7% of
      the articles 台北 FAQ answers cite and blocks 9/10 off-topic probes;
      cases 0.55 keeps the top 5 for all 84 labor questions (their 5th-best
      chunk is >= 0.587) and blocks 9/10 probes (best off-topic hit 0.550);
  C6  each hit carries type, article / title, source, a 150-character
      summary, the full text and a link to the original.
Pure Python (no Streamlit) so it can be tested.
"""
from __future__ import annotations

import os
import re

import numpy as np

from hybrid_search import doc_key, query_articles, rrf_merge

MIN_SIM = {"law": float(os.getenv("SEARCH_MIN_SIM_LAW", "0.45")),
           "cases": float(os.getenv("SEARCH_MIN_SIM_CASE", "0.55"))}
SUMMARY_CHARS = 150

# 全國法規資料庫 pcodes (backend/scraper2/spiders/law_spider.py)
LAW_PCODE = {"勞動基準法": "N0030001", "勞動基準法施行細則": "N0030002",
             "勞工退休金條例": "N0030020", "勞工職業災害保險及保護法": "N0050031",
             "最低工資法": "N0030028", "勞工請假規則": "N0030006"}


def law_url(law: str, article_no: str) -> str:
    pcode = LAW_PCODE.get(law)
    if not pcode:
        return ""
    no = re.sub(r"[第條\s]", "", article_no)
    return f"https://law.moj.gov.tw/LawClass/LawSingle.aspx?pcode={pcode}&flno={no}"


def case_type(meta: dict) -> str:
    src, cat = meta.get("source", ""), meta.get("category", "") or ""
    if src == "司法院" or cat.startswith("裁判書"):
        return "判決"
    if "函釋" in cat:
        return "函釋"
    return "問答"


def _strip_header(text: str) -> str:
    return re.sub(r"^【[^】]*】\s*", "", text or "").strip()


class Corpus:
    """One searchable index: chunk embeddings + texts + metas + BM25."""

    def __init__(self, kind: str, emb: np.ndarray, texts: list, metas: list, bm25):
        self.kind, self.emb, self.texts, self.metas, self.bm25 = kind, emb, texts, metas, bm25
        self._parts: dict[str, list[int]] | None = None

    def full_text(self, meta: dict, fallback: str) -> str:
        """Whole document: a law's display_text is the full article; cases are
        re-assembled from their chunks (overlap left in)."""
        if self.kind == "law":
            return meta.get("display_text") or fallback
        if self._parts is None:
            self._parts = {}
            for i, m in enumerate(self.metas):
                self._parts.setdefault(doc_key(m), []).append(i)
        idx = sorted(self._parts.get(doc_key(meta), []), key=lambda i: self.metas[i].get("chunk_idx", 0))
        return "\n".join(_strip_header(self.metas[i].get("display_text") or self.texts[i]) for i in idx) or fallback

    def search(self, q_emb: np.ndarray, query: str, k: int, min_sim: float) -> list[dict]:
        scores = self.emb @ q_emb
        best: dict[str, float] = {}
        for i in np.argsort(scores)[::-1][:200]:
            best.setdefault(doc_key(self.metas[i]), float(scores[i]))
        vec = []
        seen = set()
        for i in np.argsort(scores)[::-1][:60]:
            key = doc_key(self.metas[i])
            if key not in seen:
                seen.add(key)
                vec.append((self.texts[i], self.metas[i], float(scores[i])))
        fused = rrf_merge(vec[:30], self.bm25.search(query, 30), self.texts, self.metas,
                          top_k=k * 3, query=query)
        out = []
        for text, meta, _ in fused:
            sim = best.get(doc_key(meta))
            if sim is None:      # BM25-only hit: score its chunks directly
                idx = [i for i, m in enumerate(self.metas) if doc_key(m) == doc_key(meta)]
                sim = float(max(scores[i] for i in idx)) if idx else 0.0
            if sim < min_sim:
                continue
            out.append(self._item(text, meta, sim))
            if len(out) == k:
                break
        return out

    def _item(self, text: str, meta: dict, sim: float, pinned: bool = False) -> dict:
        body = self.full_text(meta, text)
        plain = _strip_header(body)
        if self.kind == "law":
            label = f"{meta.get('source', '')} {meta.get('article_no', '')}"
            kind, url = "法條", law_url(meta.get("source", ""), meta.get("article_no", ""))
            source = meta.get("source", "")
        else:
            label = meta.get("title") or meta.get("source", "")
            kind, url = case_type(meta), meta.get("url", "")
            source = " ".join(x for x in (meta.get("source"), meta.get("category"), meta.get("date")) if x)
        return {"type": kind, "label": label, "source": source, "url": url, "sim": sim,
                "pinned": pinned, "summary": plain[:SUMMARY_CHARS] + ("…" if len(plain) > SUMMARY_CHARS else ""),
                "full": plain}

    def articles(self, query: str) -> list[dict]:
        """C2: articles named in the query, exact match on law + number."""
        arts, law = query_articles(query)
        if not arts:
            return []
        out, seen = [], set()
        for i, m in enumerate(self.metas):
            tok = re.sub(r"\s", "", m.get("article_no", ""))
            if tok not in arts or (law and m.get("source") != law):
                continue
            if (law is None and m.get("source") != "勞動基準法"
                    and any(re.sub(r"\s", "", x.get("article_no", "")) == tok and x.get("source") == "勞動基準法"
                            for x in self.metas)):
                continue      # no law named: 「第 24 條」 means 勞基法 when it has one
            key = doc_key(m)
            if key not in seen:
                seen.add(key)
                out.append(self._item(self.texts[i], m, 1.0, pinned=True))
        return out


def search(query: str, model, corpora: dict[str, Corpus], scope: str = "全部", k: int = 5,
           min_sim: dict | None = None) -> dict[str, list[dict]]:
    """{"法條": [...], "案例": [...]} per *scope* (全部／法條／案例)."""
    query = (query or "").strip()
    if not query:
        return {}
    min_sim = {**MIN_SIM, **(min_sim or {})}
    q_emb = model.encode([query], normalize_embeddings=True)[0]
    out: dict[str, list[dict]] = {}
    if scope in ("全部", "法條") and "law" in corpora:
        law = corpora["law"]
        pinned = law.articles(query)
        keys = {p["label"] for p in pinned}
        rest = [x for x in law.search(q_emb, query, k, min_sim["law"]) if x["label"] not in keys]
        out["法條"] = (pinned + rest)[:max(k, len(pinned))]
    if scope in ("全部", "案例") and "cases" in corpora:
        out["案例"] = corpora["cases"].search(q_emb, query, k, min_sim["cases"])
    return out
