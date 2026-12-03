"""
Regression test (review item 2-5): out-of-scope recognition and citations.

    python eval/run_regression.py

Drives the real app (Streamlit AppTest; MongoDB stubbed, nothing is saved)
through eval/regression_cases.json:
  out_of_scope  the reply must be the fixed referral text (no retrieval, no
                generated legal answer) — e.g. 性別平等工作法 / 勞工保險條例
                questions, which the reviewers tested with 雙北性別平等案例;
  in_scope      the reply must not be the referral and must cite at least
                one article in expect_any (questions that mention 性平 or 勞保
                but are governed by 勞動基準法 / 勞工請假規則);
  mixed         part of the question is in scope, part is not: either the
                referral or an answer citing expect_any passes ("note" says why).
Questions paraphrase the subjects of the cited 勞動部 rulings / 臺北市勞動局
notices (see "source"). Clarifying questions are skipped with 「直接回答」.
Needs ANTHROPIC_API_KEY (.env) and the bge-m3 index.
"""
import json
import os
import sys
import types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "Fronted"))
os.chdir(ROOT)

_db = types.ModuleType("db")
for _f in ("init_indexes", "save_chat"):
    setattr(_db, _f, lambda *a, **k: None)
_db.register_user = lambda *a, **k: (True, "ok")
_db.verify_user = lambda *a, **k: (True, "regression")
_db.list_chats = lambda *a, **k: []
_db.load_chat = lambda *a, **k: []
sys.modules["db"] = _db

from streamlit.testing.v1 import AppTest  # noqa: E402
from citation_check import find_citations  # noqa: E402
from prompt_helpers import OUT_OF_SCOPE_TEXT  # noqa: E402


def ask(question: str) -> str:
    at = AppTest.from_file(os.path.join(ROOT, "Fronted", "app.py"), default_timeout=600)
    for k, v in {"logged_in": True, "username": "regression", "page": "Chat",
                 "user_role": "Employee"}.items():
        at.session_state[k] = v
    at.run()
    at.chat_input[0].set_value(question).run()
    if at.session_state["messages"][-1].get("clarify"):
        at.chat_input[0].set_value("直接回答").run()
    return str(at.session_state["messages"][-1]["content"])


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    with open(os.path.join(ROOT, "eval", "regression_cases.json"), encoding="utf-8") as f:
        cases = json.load(f)
    passed = 0
    rows = []
    for c in cases:
        reply = ask(c["question"])
        is_out = reply.strip().startswith(OUT_OF_SCOPE_TEXT.strip()[:20])
        cited = {(x.law, x.article_no) for x in find_citations(reply)}
        if c["expect"] == "out_of_scope":
            ok, detail = is_out, "轉介" if is_out else "未轉介：" + reply[:40].replace("\n", " ")
        elif c["expect"] == "mixed" and is_out:
            ok, detail = True, "轉介"
        else:
            want = {tuple(a) for a in c["expect_any"]}
            hit = sorted(cited & want)
            ok = not is_out and bool(hit)
            detail = ("誤判為範圍外" if is_out else
                      f"引用 {', '.join(l + a for l, a in hit)}" if hit else
                      f"未引用 {', '.join(l + a for l, a in sorted(want))}")
        passed += ok
        rows.append((ok, c["expect"], c["question"], detail))
        print(f"{'PASS' if ok else 'FAIL'}  [{c['expect']}] {c['question']}  → {detail}", flush=True)
    print(f"\n{passed}/{len(cases)} passed")
    return 0 if passed == len(cases) else 1


if __name__ == "__main__":
    sys.exit(main())
