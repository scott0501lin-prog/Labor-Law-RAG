"""
End-to-end response time (review items 4-1 / 4-6), measured in the real app.

    python eval/benchmark_e2e.py              # all 84 台北 FAQ test questions
    python eval/benchmark_e2e.py --limit 20

Each question is asked in a fresh chat (Streamlit AppTest; MongoDB stubbed,
nothing is saved). If the app asks clarifying questions, that reply is timed
too, then 「直接回答」 is sent to get an answer. Times come from the app's own
log (rag_timing.log):
  intent_call  the intent/clarify Claude call
  total        retrieval + generation in query_rag_system
  e2e          intent_call + total = submit → last word of the answer
  ttft         first visible word of the answer, from the start of generation
Writes eval/benchmark_e2e_results.json and prints a summary. Models and
indexes are loaded once before timing starts (start-up is not a question).
"""
import argparse
import json
import os
import re
import statistics as st
import sys
import types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "Fronted"))
os.chdir(ROOT)

_db = types.ModuleType("db")
for _f in ("init_indexes", "save_chat"):
    setattr(_db, _f, lambda *a, **k: None)
_db.register_user = lambda *a, **k: (True, "ok")
_db.verify_user = lambda *a, **k: (True, "bench")
_db.list_chats = lambda *a, **k: []
_db.load_chat = lambda *a, **k: []
sys.modules["db"] = _db

from streamlit.testing.v1 import AppTest  # noqa: E402

LOG = os.path.join(ROOT, "rag_timing.log")
_NUM = r"([\d.]+)s"


def _new_app():
    at = AppTest.from_file(os.path.join(ROOT, "Fronted", "app.py"), default_timeout=600)
    for k, v in {"logged_in": True, "username": "bench", "page": "Chat", "user_role": "Employee"}.items():
        at.session_state[k] = v
    at.run()
    return at


def _log_lines() -> list[str]:
    if not os.path.exists(LOG):
        return []
    with open(LOG, encoding="utf-8") as f:
        return f.read().splitlines()


def _field(line: str, name: str) -> float | None:
    m = re.search(rf"\b{name}={_NUM}", line)
    return float(m.group(1)) if m else None


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    with open(os.path.join(ROOT, "eval", "taipei_faq_testset.json"), encoding="utf-8") as f:
        qs = [x["question"] for x in json.load(f)]
    if args.limit:
        qs = qs[:args.limit]

    _new_app()                                  # warm-up: model + indexes
    rows = []
    for n, q in enumerate(qs, 1):
        start = len(_log_lines())
        at = _new_app()
        at.chat_input[0].set_value(q).run()
        clarified = bool(at.session_state["messages"][-1].get("clarify"))
        if clarified:
            at.chat_input[0].set_value("直接回答").run()
        new = _log_lines()[start:]
        clar = next((l for l in new if " clarify " in l), None)
        ans = next((l for l in reversed(new) if " e2e=" in l and " clarify " not in l), None)
        out_scope = ans is None and any("out_of_scope" in l for l in new)
        row = {"q": q, "clarified": clarified, "out_of_scope": out_scope,
               "clarify_s": _field(clar, "e2e") if clar else None,
               "intent_s": _field(ans, "intent_call") if ans else None,
               "ttft_s": _field(ans, "ttft") if ans else None,
               "e2e_s": _field(ans, "e2e") if ans else None}
        rows.append(row)
        print(f"{n:>3} {row['e2e_s'] or '-':>6} {'(clarify %.1fs)' % row['clarify_s'] if row['clarify_s'] else ''} {q[:30]}",
              flush=True)

    with open(os.path.join(ROOT, "eval", "benchmark_e2e_results.json"), "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=1)

    e2e = [r["e2e_s"] for r in rows if r["e2e_s"]]
    ttft = [r["ttft_s"] for r in rows if r["ttft_s"]]
    intent = [r["intent_s"] for r in rows if r["intent_s"]]
    clar = [r["clarify_s"] for r in rows if r["clarify_s"]]
    p90 = sorted(e2e)[int(0.9 * (len(e2e) - 1))] if e2e else 0
    print(f"\nanswers timed: {len(e2e)}/{len(rows)}  (clarifying questions asked: {len(clar)}, "
          f"out of scope: {sum(r['out_of_scope'] for r in rows)})")
    print(f"end-to-end (submit -> last word): mean {st.mean(e2e):.1f}s  median {st.median(e2e):.1f}s  "
          f"p90 {p90:.1f}s  max {max(e2e):.1f}s  <=10s {sum(x <= 10 for x in e2e)}/{len(e2e)}")
    print(f"  intent call: mean {st.mean(intent):.1f}s   first word (from generation start): mean {st.mean(ttft):.1f}s")
    if clar:
        print(f"clarifying reply: mean {st.mean(clar):.1f}s  max {max(clar):.1f}s")


if __name__ == "__main__":
    main()
