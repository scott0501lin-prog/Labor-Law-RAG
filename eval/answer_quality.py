"""
Answer-quality evaluation on the 台北市勞動局常見問答 test set.

    python eval/answer_quality.py               # fixed 20-question sample
    python eval/answer_quality.py --all         # all 84 questions
    python eval/answer_quality.py --rejudge     # re-grade saved answers only

Retrieval is measured elsewhere (eval_retrieval.py); this measures the answer
the user reads. Each question is asked in a fresh chat of the real app
(Streamlit AppTest; MongoDB stubbed, nothing saved); clarifying questions are
skipped with 「直接回答」 (the FAQ questions are general, there are no facts
to give). Every answer is then scored three ways:

  automatic  law_hit   cites at least one article the 勞動局 answer cites
             law_all   cites all of them
             numbers   share of the numbers in the 勞動局 answer (30 人, 30 日,
                       6% …; article numbers excluded) that also appear
             cite_ok   the app's own citation check found no problem
  judge      a different, stronger model (JUDGE_MODEL) compares the answer
             with the 勞動局 answer: correct 0–2, complete 0–2, plus the
             points missed and the statements that contradict it
  people     eval/answer_quality_sheet.csv — the same columns left blank for
             teammates (rubric: eval/answer_quality_rubric.md), so the judge
             can be checked against human grades

The 20-question sample is drawn per category in proportion to the test set
with a fixed seed, so reruns compare the same questions.
Writes eval/answer_quality_results.json and eval/answer_quality_sheet.csv.
Needs ANTHROPIC_API_KEY (.env) and the bge-m3 index.
"""
import argparse
import csv
import json
import os
import random
import re
import sys
import types
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "Fronted"))
os.chdir(ROOT)

TESTSET = os.path.join(ROOT, "eval", "taipei_faq_testset.json")
OUT_JSON = os.path.join(ROOT, "eval", "answer_quality_results.json")
OUT_CSV = os.path.join(ROOT, "eval", "answer_quality_sheet.csv")
SAMPLE_N, SEED = 20, 20261216
TAIPEI = "臺北市政府勞動局"
JUDGE_MODEL = "claude-sonnet-5-5"   # not the answer model (Haiku), so it doesn't grade its own style

JUDGE_SYSTEM = """你是台灣勞動法規的評分員。請比較「系統回答」與「參考答案」（臺北市政府勞動局常見問答），依下列標準評分，
只輸出 JSON，不要輸出其他文字。

評分標準：
- correct（正確性）
  2：結論與參考答案一致，引用的規定沒有錯誤
  1：結論大致一致，但有小錯誤、說法不精確，或把有條件的規定說成一律適用
  0：結論與參考答案相反，或有重大法律錯誤（例如數字、期限、適用對象錯誤）
- complete（完整性）
  2：涵蓋參考答案的所有重點（條件、數字、期限、程序）
  1：涵蓋主要結論，但漏掉部分重點
  0：沒有回答到參考答案的主要結論
- missing：參考答案有、系統回答沒有的重點（每點一句話，沒有就給空陣列）
- contradictions：系統回答中與參考答案矛盾的說法（引用原句，沒有就給空陣列）
- reference_outdated：參考答案若可能因法規修正而過時（例如提到已廢止的條文或舊的金額），填 true 並在 note 說明；
  此時依現行規定判斷正確性，不要因為和過時內容不同而扣分
- note：一句話說明評分理由

系統回答多出的內容（例如額外的提醒）只要沒有錯誤就不扣分。

回傳格式：
{"correct": 0-2, "complete": 0-2, "missing": [], "contradictions": [], "reference_outdated": false, "note": ""}"""


def _stub_db():
    db = types.ModuleType("db")
    for f in ("init_indexes", "save_chat"):
        setattr(db, f, lambda *a, **k: None)
    db.register_user = lambda *a, **k: (True, "ok")
    db.verify_user = lambda *a, **k: (True, "quality")
    db.list_chats = lambda *a, **k: []
    db.load_chat = lambda *a, **k: []
    sys.modules["db"] = db


def sample(items: list[dict], n: int = SAMPLE_N, seed: int = SEED) -> list[dict]:
    """n items, per category in proportion to the set (largest remainder)."""
    by_cat = defaultdict(list)
    for it in items:
        by_cat[it["category"]].append(it)
    exact = {c: n * len(v) / len(items) for c, v in by_cat.items()}
    quota = {c: int(x) for c, x in exact.items()}
    for c in sorted(exact, key=lambda c: (-(exact[c] - quota[c]), c))[: n - sum(quota.values())]:
        quota[c] += 1
    rng = random.Random(seed)
    picked = []
    for c in sorted(by_cat):
        picked += rng.sample(by_cat[c], quota[c])
    order = {it["id"]: i for i, it in enumerate(items)}
    return sorted(picked, key=lambda it: order[it["id"]])


_ARTICLE_REF = re.compile(r"第\s*[\d一二三四五六七八九十百]+\s*(?:條(?:之\s*\d+)?|項|款)|\d+\s*條(?:之\d+)?")
_DATE = re.compile(r"\d+\s*年\s*\d+\s*月\s*\d+\s*日")


_QTY = re.compile(r"(\d[\d,]*(?:\.\d+)?)\s*(人|日|天|小時|個月|月|年|元|%|％|倍|週|星期)")


def key_numbers(text: str) -> set[str]:
    """Quantities with a unit (30 人, 14 日, 6 個月, 36,000 元) — not list
    numbers, article references, dates or ruling numbers."""
    t = _DATE.sub(" ", _ARTICLE_REF.sub(" ", text or ""))
    return {n.replace(",", "") + u.replace("％", "%").replace("天", "日")
            for n, u in _QTY.findall(t)}


def strip_check(answer: str) -> str:
    """The answer without the app's citation-check footer."""
    return re.split(r"\n\n> (?:🔎|⚠️) \*\*引用核對\*\*", answer)[0].strip()


def auto_scores(item: dict, answer: str) -> dict:
    from citation_check import find_citations
    from prompt_helpers import OUT_OF_SCOPE_TEXT
    body = strip_check(answer)
    cited = {(c.law, c.article_no) for c in find_citations(body)}
    want = {(e["law"], e["article_no"]) for e in item["expected"]}
    ref_nums = key_numbers(item["answer"])
    ans_nums = key_numbers(body)
    return {
        "out_of_scope": answer.strip().startswith(OUT_OF_SCOPE_TEXT.strip()[:20]),
        "law_hit": bool(cited & want),
        "law_all": want <= cited,
        "numbers": (len(ref_nums & ans_nums) / len(ref_nums)) if ref_nums else None,
        "numbers_missing": sorted(ref_nums - ans_nums),
        "cite_ok": "🔎 **引用核對**" in answer and "⚠️ **引用核對**" not in answer,
        "cited": sorted(f"{l}{a}" for l, a in cited),
    }


def ask(question: str) -> tuple[str, bool]:
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(os.path.join(ROOT, "Fronted", "app.py"), default_timeout=600)
    for k, v in {"logged_in": True, "username": "quality", "page": "Chat", "user_role": "Employee"}.items():
        at.session_state[k] = v
    at.run()
    at.chat_input[0].set_value(question).run()
    clarified = bool(at.session_state["messages"][-1].get("clarify"))
    if clarified:
        at.chat_input[0].set_value("直接回答").run()
    return str(at.session_state["messages"][-1]["content"]), clarified


def judge(client, item: dict, answer: str, source: str = TAIPEI) -> dict:
    """*source*: the bureau whose FAQ gave the reference answer (the Taipei
    prompt stays word for word as before)."""
    user = (f"## 問題\n{item['question']}\n\n## 參考答案（{source}）\n{item['answer']}\n\n"
            f"## 系統回答\n{strip_check(answer)}")
    resp = client.messages.create(model=JUDGE_MODEL, max_tokens=4000,
                                  system=JUDGE_SYSTEM.replace(TAIPEI, source),
                                  thinking={"type": "adaptive"}, output_config={"effort": "medium"},
                                  messages=[{"role": "user", "content": user}])
    usage = {"in": resp.usage.input_tokens, "out": resp.usage.output_tokens}
    if resp.stop_reason == "refusal":
        return {"error": "refusal", "_usage": usage}
    text = "".join(b.text for b in resp.content if b.type == "text").strip()
    m = re.search(r"\{.*\}", text, re.S)
    try:
        out = json.loads(m.group(0)) if m else {"error": text[:200]}
    except json.JSONDecodeError:
        out = {"error": text[:200]}
    out["_usage"] = usage
    return out


def write_sheet(rows: list[dict]) -> None:
    cols = ["id", "類別", "問題", "參考答案（勞動局）", "系統回答", "引用法條", "應引用法條",
            "機器-正確(0-2)", "機器-完整(0-2)", "機器-理由",
            "人工-正確(0-2)", "人工-完整(0-2)", "人工-清楚易懂(0-2)", "評分人", "備註"]
    with open(OUT_CSV, "w", encoding="utf-8-sig", newline="") as f:   # BOM so Excel opens it as UTF-8
        w = csv.writer(f)
        w.writerow(cols)
        for r in rows:
            j = r.get("judge") or {}
            w.writerow([r["id"], r["category"].replace("常見問答-", ""), r["question"], r["reference"],
                        strip_check(r["answer"]), "、".join(r["auto"]["cited"]),
                        "、".join(f"{e['law']}{e['article_no'].replace(' ', '')}" for e in r["expected"]),
                        j.get("correct", ""), j.get("complete", ""), j.get("note", ""),
                        "", "", "", "", ""])


def summarize(rows: list[dict]) -> None:
    n = len(rows)
    js = [r["judge"] for r in rows if r.get("judge") and "error" not in r["judge"]]
    def pct(k):
        return sum(bool(r["auto"][k]) for r in rows) / n
    nums = [r["auto"]["numbers"] for r in rows if r["auto"]["numbers"] is not None]
    print(f"\n題數 {n}（反問後直接回答 {sum(r['clarified'] for r in rows)} 題，誤判範圍外 "
          f"{sum(r['auto']['out_of_scope'] for r in rows)} 題）")
    print(f"引用到應引用法條（任一）{pct('law_hit'):.0%}　全部 {pct('law_all'):.0%}　引用核對無問題 {pct('cite_ok'):.0%}")
    if nums:
        print(f"參考答案關鍵數字出現率 平均 {sum(nums) / len(nums):.0%}（{len(nums)} 題有數字）")
    if js:
        c = [j["correct"] for j in js]
        k = [j["complete"] for j in js]
        print(f"評分模型（{JUDGE_MODEL}，{len(js)} 題）正確性 平均 {sum(c) / len(c):.2f}/2 "
              f"（2 分 {c.count(2)}、1 分 {c.count(1)}、0 分 {c.count(0)}）；"
              f"完整性 平均 {sum(k) / len(k):.2f}/2（2 分 {k.count(2)}、1 分 {k.count(1)}、0 分 {k.count(0)}）")
        print(f"參考答案可能過時 {sum(bool(j.get('reference_outdated')) for j in js)} 題")
    for r in rows:
        j = r.get("judge") or {}
        if j.get("correct", 2) < 2 or j.get("contradictions"):
            print(f"\n- {r['id']} {r['question']}\n  正確 {j.get('correct')} 完整 {j.get('complete')}：{j.get('note')}")
            for x in j.get("contradictions") or []:
                print(f"    矛盾：{x}")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true", help="all 84 questions instead of the 20-question sample")
    ap.add_argument("--rejudge", action="store_true", help="re-grade the saved answers without asking again")
    ap.add_argument("--no-judge", action="store_true")
    ap.add_argument("--testset", default=TESTSET, help="another test set, e.g. eval/city_faq_testset.json")
    ap.add_argument("--tag", default="", help="suffix for the output files, e.g. city")
    args = ap.parse_args()
    global OUT_JSON, OUT_CSV
    if args.tag:
        OUT_JSON = OUT_JSON.replace(".json", f"_{args.tag}.json")
        OUT_CSV = OUT_CSV.replace(".csv", f"_{args.tag}.csv")

    if args.rejudge:
        with open(OUT_JSON, encoding="utf-8") as f:
            rows = json.load(f)["rows"]
    else:
        _stub_db()
        with open(args.testset, encoding="utf-8") as f:
            items = json.load(f)
        chosen = items if args.all else sample(items)
        rows = []
        for i, it in enumerate(chosen, 1):
            answer, clarified = ask(it["question"])
            rows.append({"id": it["id"], "category": it["category"], "question": it["question"],
                         "reference": it["answer"], "url": it.get("url"), "expected": it["expected"],
                         "source": it.get("source") or TAIPEI,
                         "answer": answer, "clarified": clarified})
            print(f"[{i}/{len(chosen)}] {it['question']}", flush=True)

    for r in rows:
        r["auto"] = auto_scores({"expected": r["expected"], "answer": r["reference"]}, r["answer"])
    if not args.no_judge:
        from dotenv import load_dotenv
        import anthropic
        load_dotenv(os.path.join(ROOT, ".env"))
        client = anthropic.Anthropic()
        for r in rows:
            r["judge"] = judge(client, {"question": r["question"], "answer": r["reference"]}, r["answer"],
                               r.get("source") or TAIPEI)
        used = [r["judge"].get("_usage") for r in rows if r.get("judge") and r["judge"].get("_usage")]
        if used:
            tin, tout = sum(u["in"] for u in used), sum(u["out"] for u in used)
            print(f"judge tokens: in {tin:,} out {tout:,} ≈ US${tin * 2e-6 + tout * 10e-6:.2f} "
                  f"({JUDGE_MODEL} $2/$10 per MTok)")

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump({"judge_model": None if args.no_judge else JUDGE_MODEL, "rows": rows}, f,
                  ensure_ascii=False, indent=1)
    write_sheet(rows)
    summarize(rows)
    print(f"\n→ {os.path.relpath(OUT_JSON, ROOT)}、{os.path.relpath(OUT_CSV, ROOT)}")


if __name__ == "__main__":
    main()
