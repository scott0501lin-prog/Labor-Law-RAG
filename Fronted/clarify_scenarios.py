"""
Clarifying-question catalogue (team document 「情境」, 2026-11).

The intent call only picks a scenario and the question ids whose answers are
missing and would change the answer; the wording and options come from here,
so the same situation is always asked the same way. Options are fixed where
the answer is a choice; free-form answers (amounts, dates, descriptions) get
an empty list and are shown as text inputs.
Pure Python (no Streamlit).
"""
from __future__ import annotations

import re as _re

YES_NO = ["有", "沒有"]

# key: (name, example question, [(id, question, options), ...])
SCENARIOS: dict[str, tuple[str, str, list[tuple[str, str, list[str]]]]] = {
    "wage": ("工資與薪資問題", "公司沒有發薪水是否合法？", [
        ("w1", "請問公司目前積欠您多少薪資？", []),
        ("w2", "公司原本約定每月幾號發放薪水？", []),
        ("w3", "公司目前已經延遲多久尚未發薪？", ["未滿 1 個月", "1 到 3 個月", "超過 3 個月"]),
        ("w4", "您是正職、兼職、工讀生還是約聘人員？", ["正職", "兼職", "工讀生", "約聘人員"]),
        ("w5", "公司是否有告知延遲發薪的原因？", ["有告知", "沒有告知"]),
    ]),
    "hours": ("工時與加班問題", "公司要求加班是否合法？", [
        ("h1", "您每天正常工作時間是幾點到幾點？", []),
        ("h2", "您平均每天加班幾小時？", []),
        ("h3", "您每週實際工作幾天？", ["5 天", "6 天", "7 天"]),
        ("h4", "公司是否有事先要求或安排加班？", ["公司要求或安排", "沒有，是自己留下", "不確定"]),
        ("h5", "公司是否有提供加班費或補休？", ["有加班費", "有補休", "都沒有"]),
        ("h6", "公司是否有記錄您的實際出勤時間？", ["有打卡或紀錄", "沒有紀錄", "不確定"]),
    ]),
    "overtime_pay": ("加班費問題", "公司沒有給加班費是否合法？", [
        ("o1", "您的每月薪資是多少？", []),
        ("o2", "您是在平日、休息日還是國定假日加班？", ["平日", "休息日", "國定假日", "例假日"]),
        ("o3", "您總共加班幾小時？", []),
        ("o4", "公司是否有計算加班時數？", ["有", "沒有", "不確定"]),
        ("o5", "公司是否曾以責任制為理由拒絕支付加班費？", YES_NO),
    ]),
    "rest_day": ("休假與例假問題", "公司不讓我休假是否合法？", [
        ("r1", "您目前一週休息幾天？", ["2 天", "1 天", "不到 1 天"]),
        ("r2", "公司是否要求您連續多日工作？", ["是", "否"]),
        ("r3", "公司要求您在哪一天出勤？", []),
        ("r4", "當天屬於例假、休息日還是國定假日？", ["例假", "休息日", "國定假日", "不確定"]),
        ("r5", "公司是否有提供加班費或補休？", ["有加班費", "有補休", "都沒有"]),
    ]),
    "annual_leave": ("特別休假問題", "公司不讓我請特休是否合法？", [
        ("a1", "您在公司工作多久了？", []),
        ("a2", "您目前還剩下幾天特別休假？", []),
        ("a3", "您是否已經向主管提出特休申請？", ["已經申請", "還沒申請"]),
        ("a4", "公司拒絕您請假的理由是什麼？", []),
        ("a5", "您是否已經離職？如果已離職，離職日期是哪一天？", []),
    ]),
    "dismissal": ("資遣與解僱問題", "公司可以無故開除我嗎？", [
        ("d1", "公司是否已經正式通知您解僱或資遣？", ["已經書面通知", "口頭告知", "還沒有"]),
        ("d2", "公司通知解僱的理由是什麼？", []),
        ("d3", "您在公司工作多久了？", []),
        ("d4", "公司是否有提前通知您？", YES_NO),
        ("d5", "公司是否有支付資遣費？", ["有", "沒有", "還不知道"]),
        ("d6", "公司是否要求您簽署自願離職書？", YES_NO),
        # 不在團隊「情境」文件中：2026-12-07 新增。資遣費的算法取決於新舊制（勞基法 §17：
        # 每年 1 個月、無上限；勞退條例 §12：每年 0.5 個月、最多 6 個月）與平均工資，
        # 原本清單沒有這兩題，問「資遣費怎麼算」時只能挑到與計算無關的題目。
        ("d7", "您適用勞退新制還是舊制？", ["新制", "舊制", "兩者都有（94 年 7 月前就到職）", "不確定"]),
        ("d8", "您離職前 6 個月的平均月薪大約是多少？", []),
    ]),
    # 不在團隊「情境」文件中：2026-12-05 新增。勞工自己要離職（辭職）與雇主終止契約（dismissal）
    # 適用的規定不同（勞基法第 15、15-1、16、19 條），原本會被誤歸到 dismissal 而問出無關的題目。
    "resignation": ("勞工自請離職問題", "我想離職，公司不讓我走可以嗎？", [
        ("s1", "您在公司工作多久了？", []),
        ("s2", "您的勞動契約有約定工作期限嗎？", ["沒有約定期限", "有約定期限（定期契約）", "不確定"]),
        ("s3", "公司是否和您約定最低服務年限或離職違約金？", ["有", "沒有", "不確定"]),
    ]),
    # 不在團隊「情境」文件中：2026-12-08 新增。原本清單沒有請假情境，病假問題只能歸到 other，
    # 問出年資、證明、是否反映等與結論無關的通用題。病假工資取決於一年內累計天數
    # （勞工請假規則 §4 III：30 日內折半發給）；全勤獎金只能依比例扣（§9 II）。
    "sick_leave": ("病假與請假扣薪問題", "請病假公司可以扣全薪嗎？", [
        ("l1", "今年（含這次）您累計請了幾天普通傷病假？", ["30 天以內", "超過 30 天", "不確定"]),
        ("l2", "公司扣的是請假當天的工資，還是全勤獎金？", ["當天工資", "全勤獎金", "兩者都扣"]),
    ]),
    # 不在團隊「情境」文件中：2026-12-21 新增。事假依法不給工資（勞工請假規則 §7），天數不影響結論；
    # 能不能扣全勤獎金只取決於是否為親自照顧家庭成員而請（§9 I ③）。
    "personal_leave": ("事假與全勤獎金問題", "請事假公司可以扣全勤獎金嗎？", [
        ("e1", "這次請事假，是為了親自照顧家人嗎？（例如家人生病、受傷需要照顧）", ["是", "不是"]),
    ]),
    "contract": ("勞動契約問題", "公司可以任意更改我的工作內容嗎？", [
        ("c1", "您原本的工作職務是什麼？", []),
        ("c2", "公司希望將您的工作調整成什麼內容？", []),
        ("c3", "公司是否有告知調動原因？", YES_NO),
        ("c4", "工作地點是否有所變更？", ["有變更", "沒有變更"]),
        ("c5", "調動後的薪資及工作條件是否受到影響？", ["沒有影響", "變差"]),
    ]),
    "injury": ("職業災害問題", "工作受傷，公司需要負責嗎？", [
        ("i1", "您是在工作中還是上下班途中受傷？", ["工作中", "上下班途中"]),
        ("i2", "受傷的原因及經過是什麼？", []),
        ("i3", "是否有就醫及取得診斷證明？", ["有", "還沒有"]),
        ("i4", "公司是否知道您發生職業災害？", ["知道", "不知道"]),
        ("i5", "您目前是否因傷勢而無法工作？", ["無法工作", "可以工作"]),
        ("i6", "公司是否有提供相關補償？", ["有", "沒有", "還沒討論"]),
    ]),
    "pension": ("勞工退休金問題", "公司沒有提繳 6% 退休金是否合法？", [
        ("p1", "您目前任職的公司是哪一類型的事業單位？", []),
        ("p2", "您在公司任職多久了？", []),
        ("p3", "您是否有查詢過勞退個人專戶？", ["查過", "沒查過"]),
        ("p4", "公司是否曾告知退休金提繳方式？", YES_NO),
        ("p5", "您是否知道公司每月是否有提繳退休金？", ["有提繳", "沒有提繳", "不知道"]),
    ]),
    "penalty": ("違法裁罰與申訴問題", "公司違反勞基法會被罰多少錢？", [
        ("v1", "公司具體違反哪一項勞動法令？", []),
        ("v2", "發生違規的時間是什麼時候？", []),
        ("v3", "公司是否曾經發生相同違規情形？", ["有", "沒有", "不知道"]),
        ("v4", "是否有相關證據，例如薪資單、出勤紀錄或勞動契約？", YES_NO),
        ("v5", "您是否已經向地方勞工主管機關提出申訴？", ["已經申訴", "還沒有"]),
    ]),
}

# 「建議加入的通用反問問題」. Only g4 is offered to the model, for messages that
# don't say what happened; g2 is also used by the 試算 path when tenure is
# missing. The rest never changed an answer and are kept for reference.
UNCLEAR_ID = "g4"
GENERIC: list[tuple[str, str, list[str]]] = [
    ("g1", "請問事情發生在什麼時候？", []),
    ("g2", "您在這家公司工作多久了？", []),
    ("g3", "您目前是正職、兼職還是工讀生？", ["正職", "兼職", "工讀生"]),
    ("g4", "公司具體做了什麼事情？", []),
    ("g5", "您是否有相關紀錄或證明？", YES_NO),
    ("g6", "您是否曾向公司反映？公司如何回覆？", []),
    ("g7", "您希望了解法律規定、檢舉方式，還是賠償權益？", ["法律規定", "檢舉方式", "賠償權益"]),
]

_BY_ID = {qid: (q, opts) for _, _, qs in SCENARIOS.values() for qid, q, opts in qs}
_BY_ID.update({qid: (q, opts) for qid, q, opts in GENERIC})


def catalog_text() -> str:
    """The catalogue as it appears in the intent prompt."""
    lines = []
    for key, (name, example, qs) in SCENARIOS.items():
        lines.append(f"[{key}] {name}（例：「{example}」）")
        lines += [f"  {qid} {q}" + (f"（選項：{'／'.join(opts)}）" if opts else "") for qid, q, opts in qs]
    lines.append("[other] 不屬於以上情境（只有完全看不出公司做了什麼事時，才能問這一題）")
    lines += [f"  {qid} {q}" for qid, q, _ in GENERIC if qid == UNCLEAR_ID]
    return "\n".join(lines)


def scenario_questions(scenario, questions: list[dict]) -> list[dict]:
    """No matching scenario → no questions: answer directly. One exception:
    when the model can't tell what the employer did (it picks g4), ask only that."""
    if scenario in SCENARIOS:
        generic = {qid for qid, _, _ in GENERIC}
        specific = [q for q in questions if q["id"] not in generic]
        if specific:
            return specific
    return [q for q in questions if q["id"] == UNCLEAR_ID]


def parse_ask(raw) -> list[tuple[str, str, str]]:
    """The model's clarify.ask → [(question id, quoted user words, answer)],
    "" where not given. Bare ids are accepted too."""
    out = []
    for item in raw if isinstance(raw, list) else []:
        if isinstance(item, dict):
            qid, said, answer = item.get("id"), item.get("said"), item.get("answer")
        else:
            qid, said, answer = item, "", ""
        if isinstance(qid, (str, int)) and str(qid).strip():
            out.append((str(qid).strip(), said.strip() if isinstance(said, str) else "",
                        str(answer).strip() if isinstance(answer, (str, int, float)) else ""))
    return out


def _bare(text: str) -> str:
    return _re.sub(r"[\W_]+", "", text or "").lower()


def quoted_ids(raw, user_text: str) -> set[str]:
    """Ids the model marked as already answered, kept only when the words it
    quotes really are in *user_text* (an invented quote is ignored) and it could
    name the answer: one of the options, where the question has options
    (「家裡有急事」 was quoted for 「是否照顧家人」 but settles neither 是 nor 不是)."""
    text = _bare(user_text)
    out = set()
    for qid, said, answer in parse_ask(raw):
        opts = [o for o in _BY_ID.get(qid, ("", []))[1] if not o.startswith("不確定")]
        if len(_bare(said)) >= 2 and _bare(said) in text and (answer in opts if opts else answer):
            out.add(qid)
    return out


def build_questions(ids, limit: int = 3) -> list[dict]:
    """Question ids from the model → [{"id", "q", "options"}] in the given
    order; unknown ids and duplicates are dropped."""
    out, seen = [], set()
    for qid in ids if isinstance(ids, list) else []:
        qid = str(qid).strip()
        if qid in _BY_ID and qid not in seen:
            seen.add(qid)
            q, opts = _BY_ID[qid]
            out.append({"id": qid, "q": q, "options": list(opts)})
    return out[:limit]


# ── Facts the user already gave → questions that must not be asked again ──
# The intent prompt says so too, but the model still re-asked 「您在公司工作多久了？」
# after 「我打工了45天」 in one of four runs; this is the deterministic guard.
# FROZEN (2026-12-21): don't add patterns for single phrasings. New wordings are
# handled by quoted_ids(): the model quotes the user's words, code verifies them.

_CN_NUM = "0-9０-９一二兩三四五六七八九十百半"
KNOWN_FACTS: list[tuple[_re.Pattern, tuple[str, ...]]] = [
    # tenure: 「打工了45天」「工作3個月」「年資兩年」「做了半年」
    (_re.compile(rf"(?:做|工作|上班|打工|任職|待|服務|年資)[^，,。！？!?]{{0,4}}?[{_CN_NUM}]+\s*(?:天|個?月|年)"
                 rf"|[{_CN_NUM}]+\s*(?:天|個?月|年)的?年資"),
     ("s1", "d3", "a1", "p2", "g2")),
    # employment type
    (_re.compile(r"打工|工讀|兼職|正職|全職|約聘|派遣|部分工時|計時人員"), ("w4", "g3")),
    # wage amount: 「月薪5萬」「時薪 200」「薪水 3 萬 2」
    (_re.compile(rf"(?:月薪|時薪|日薪|薪水|薪資|底薪)[^，,。]{{0,3}}?[{_CN_NUM}萬千]+"), ("o1", "d8")),
    # what is deducted: 「全薪都要扣光」「扣我全勤獎金」「薪水被扣」
    (_re.compile(r"扣[^，,。]{0,4}(?:薪|工資|全勤)|(?:全薪|薪水|薪資|工資|全勤)[^，,。]{0,6}扣"), ("l2",)),
    # injury: when it happened (at work / commuting), medical treatment, unable to work
    (_re.compile(r"上班途中|下班途中|上下班途中|通勤|工作中|工作時|上班時"), ("i1",)),
    (_re.compile(r"骨折|住院|開刀|手術|就醫|看醫生|診斷|醫院|急診"), ("i3",)),
    (_re.compile(r"(?:沒辦法|無法|不能)(?:工作|上班)|休養"), ("i5",)),
    # pension plan: 「勞退新制」「舊制」「新舊制都有」
    (_re.compile(r"新制|舊制"), ("d7",)),
    # overtime day type
    (_re.compile(r"平日|休息日|例假|國定假日|國假"), ("o2", "r4")),
    # overtime hours: 「加班3小時」「多做了兩個小時」
    (_re.compile(rf"(?:加班|做|工作|上班)[^，,。]{{0,4}}?[{_CN_NUM}.]+\s*個?小時"), ("o3", "h2")),
]


def answered_ids(text: str) -> set[str]:
    """Question ids whose facts already appear in *text* (the user's messages)."""
    out: set[str] = set()
    for pat, ids in KNOWN_FACTS:
        if pat.search(text or ""):
            out.update(ids)
    return out
