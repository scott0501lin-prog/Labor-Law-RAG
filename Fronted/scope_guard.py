"""
Keep labor-condition questions in scope when the model's scope call varies.

Both the intent call and the answer call can refer a question as out of
scope. Haiku 5.5 takes no temperature, and the same question got different
calls on different runs: 「勞工是否可請安胎假？」 was referred by the intent
call on one eval run and answered on the next, though the prompt names it as
in scope (勞工請假規則 §4); 「選舉罷免投票日給假及給付工資原則」 (§37) and a
外籍移工 退休準備金 question (§56) were referred by the answer call.

Rule, in code so it is the same every time: a question that names a labor
condition and none of the out-of-scope subjects is in scope. Questions that
name an out-of-scope subject (性騷擾, 生理假, 育嬰留職停薪, 勞保 …) are left
to the model, including mixed ones (育嬰留停 then 調職), and so are questions
with no labor term at all (「股票股利要怎麼報稅？」).
Pure Python, no Streamlit.
"""
from __future__ import annotations

import re

# Subjects governed by laws outside the database (intent_config.py / system_prompt.txt).
OUT_SUBJECTS = re.compile(
    r"性騷擾|性別歧視|性別平等|性平|性工法|生理假|陪產|產檢|育嬰|家庭照顧(?!假)|"
    r"勞保|勞工保險|就業服務法|就服法|勞資爭議處理|仲裁|調解|民法|刑法|公司法|稅|"
    r"sexual|gender|harass", re.I)

# Labor conditions the database covers.
LABOR_TERMS = re.compile(
    r"勞工|員工|雇主|老闆|公司|事業單位|受僱|工資|薪|加班|延長工時|工時|休息|休假|放假|特休|"
    r"請假|病假|事假|婚假|喪假|公假|產假|安胎|資遣|解僱|開除|離職|辭職|預告|退休|勞退|年資|提撥|"
    r"職災|職業災害|工作規則|勞動契約|調動|調職|最低工資|基本工資|童工|技術生|夜間工作|"
    r"勞基|勞動基準|國定假日|獎金")


def keep_in_scope(text: str) -> bool:
    """True when *text* should be answered even if a model call says it is
    out of scope."""
    t = text or ""
    return bool(LABOR_TERMS.search(t)) and not OUT_SUBJECTS.search(t)
