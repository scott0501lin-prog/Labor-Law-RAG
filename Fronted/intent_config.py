"""
Configurable parameters and prompts for intent detection + follow-up system.
Edit this file to tune triggers, required fields, and Gemini prompts
without touching app.py.
"""
import os

from clarify_scenarios import catalog_text

# ── Feature toggle ────────────────────────────────────────────────────────────
# On by default: the intent decides which corpora are searched and which
# answer format is used (see intent_router.py). The same call also does the
# translation, so non-Chinese questions need no extra round-trip.
# Set INTENT_DETECTION=false to fall back to keyword heuristics.
ENABLE_INTENT_DETECTION = os.getenv("INTENT_DETECTION", "true").lower() == "true"

# ── Clarifying questions ──────────────────────────────────────────────────────
# When the answer depends on facts the user hasn't given (still employed? how
# many hours? company closed?), the app asks first instead of listing every
# possibility. At most MAX_FOLLOWUP_ROUNDS rounds; the user can always skip
# and get a general answer.
MAX_FOLLOWUP_ROUNDS = 2
MAX_CLARIFY_QUESTIONS = 3

# Skip condition: reply length <= SKIP_MAX_LEN AND contains a trigger keyword.
# Replies longer than SKIP_MAX_LEN are never treated as a skip request even if
# they happen to contain a trigger word (e.g. "我不知道休息日加班費怎麼算").
SKIP_FOLLOWUP_TRIGGERS = ["不知道", "不清楚", "直接回答", "算了", "隨便", "先不說", "跳過", "skip"]
SKIP_MAX_LEN = 10

# ── Prompts ───────────────────────────────────────────────────────────────────
# Placeholders (filled at runtime):
#   {history}          — recent turns as text, 「（無）」 on the first question
#   {user_message}     — the raw user input
#   {ui_lang}          — interface language (e.g. "繁體中文", "English")
#   {clarify_allowed}  — 「可以」/「不可以」: whether another clarifying round is allowed

INTENT_ANALYSIS_PROMPT = """\
你是一個勞動法諮詢助理的前置分析模組。分析使用者訊息並以 JSON 格式回傳結果。
除 JSON 本身外，請勿輸出任何其他文字（包括 ```json 標記、說明文字等）。

## 先前對話（最近幾輪，舊→新；「（無）」表示這是第一個問題）
{history}

## 使用者訊息
{user_message}

## 介面語言
{ui_lang}

## 這次是否還可以反問使用者
{clarify_allowed}

## 回傳格式（嚴格 JSON）
{{
  "translated_query": "這次問題的完整繁體中文版本（規則見說明）",
  "is_followup": true 或 false,
  "asked": "使用者真正要問的事項，15 字以內（規則見說明）",
  "intent": "solve_problem 或 find_cases 或 law_lookup 或 out_of_scope",
  "laws": ["相關法規，依關聯度排序，只能從：勞動基準法、勞動基準法施行細則、勞工退休金條例、勞工職業災害保險及保護法、最低工資法、勞工請假規則"],
  "violation": true 或 false,
  "overtime": {{"day_type": "平日／休息日／國定假日／例假日 或 null", "hours": 數字或 null,
               "monthly_wage": 數字或 null, "hourly_wage": 數字或 null}} 或 null,
  "calc": {{"type": "severance／annual_leave／notice", "years": 整數或 null, "months": 整數或 null,
            "days": 整數或 null, "monthly_wage": 數字或 null, "pension": "新制／舊制 或 null"}} 或 null,
  "clarify": {{
    "needed": true 或 false,
    "scenario": "反問清單中的情境代號，或 other",
    "ask": [{{"id": "問題代號，例如 o2", "said": "使用者已回答這一題的原字片段，沒有則為空字串", "answer": "對應的答案或選項，沒有則為空字串"}}],
    "translated": [{{"q": "問題", "options": ["選項"]}}]
  }}
}}

## 說明
- translated_query：用來檢索法條與案例，必須不看先前對話也能理解。
  - 先判斷使用者訊息能不能單獨看懂：
    - 能單獨看懂（有自己的主題，例如「預告工資以何薪資為基準？」）→ 原樣輸出，
      即使和先前對話的主題相近，也不得加入先前對話的任何內容。
    - 不能單獨看懂（用「那」「這個」「這樣」「呢」「如果…呢」指涉前文、只補充條件，
      或是在回答助理的反問，例如「那休息日呢？」「如果年資三年呢？」「已離職；公司還在營運」）
      → 把先前對話的主題與使用者提供過的所有條件補回來，改寫成完整問題。
    - 訊息看得懂但缺少情境（例如前文在談女性勞工夜間工作，這次問「公司沒經過工會同意可以嗎？」）
      → 只補上前文的情境（「女性勞工夜間工作」），問句其餘部分保持原樣。
  - 使用者用「是」「不是」「有」「沒有」等簡短回答助理的反問時，要還原成完整事實寫進問題，不得省略
    （例：反問「是為了親自照顧家人嗎？」，回答「不是」→ 寫「請事假不是為了照顧家人」）。
  - 原文非繁體中文時一併翻譯成繁體中文。
- is_followup：translated_query 有用到先前對話的內容時為 true（包括回答助理的反問），否則 false。
  助理剛反問完，使用者只補充事實（例：「勞退新制，月薪4萬」）而沒有提出新問題時，即使補充的不是
  助理問的那幾題，也是在補充原問題：is_followup 為 true，translated_query 為原問題加上這些事實
- intent、laws、violation、overtime、calc、clarify 都以改寫後的完整問題判斷。
- asked：先分清楚「背景」和「要問的事」，只寫後者。例：「留職停薪期間公司可以資遣他嗎？」→「資遣是否合法」；
  「陪產假有幾天？」→「陪產假天數」。intent 依 asked 判斷，不依背景中提到的假別或法規名稱判斷。
- intent 定義：
  - solve_problem：描述自己的處境，想知道權益或怎麼處理（勞資爭議諮詢）
  - find_cases：想看案例、判決、函釋、問答或實際處理情形（例：「資遣的判決」「加班費的函釋」）
  - law_lookup：想知道某條法條或某項制度的規定內容（例：「勞基法第 30 條」「特休怎麼規定」）
  - out_of_scope：與勞動、職場無關，或明確只涉及資料庫以外的法規：性別平等工作法事項（性騷擾、性別歧視、
    育嬰留職停薪的申請與期間、陪產檢及陪產假、生理假）、勞工保險條例、就業服務法、民法、刑法、稅法、公司法
  - 問題的主要對象是生理假、陪產檢及陪產假、產檢假、育嬰留職停薪的申請與期間、性騷擾時，即使同時提到請假、工時、
    夜班或全勤獎金，仍選 out_of_scope（這些假別的給假規定在性別平等工作法，本資料庫沒有）。
    例外：產假屬勞動基準法第 50 條；家庭照顧假可依勞工請假規則第 7 條請事假；懷孕期間安胎休養
    併入住院傷病假（勞工請假規則第 4 條），這些不是 out_of_scope。
  - 問題提到其他法規或制度的名詞（例如選舉投票日、外籍移工），但問的是工資、工時、休假、請假、退休金、
    資遣等勞動條件時，不是 out_of_scope。
  - 範圍外的事項只是背景，真正要問的是勞動基準法的事項時，不是 out_of_scope。例：「育嬰留職停薪期滿復職後，
    雇主可以把他調到別的職務嗎？」問的是調動（勞動基準法第 10-1 條）；「留停期間公司可以資遣他嗎？」問的是資遣。
  - 不確定時選 solve_problem，不要選 out_of_scope
- laws：退休金提繳與個人專戶把「勞工退休金條例」排第一；職災保險給付把「勞工職業災害保險及保護法」排第一；
  最低工資把「最低工資法」排第一；婚喪病事公假把「勞工請假規則」排第一；其餘勞動條件把「勞動基準法」排第一；
  問施行細則才把施行細則排第一。out_of_scope 時給空陣列
- violation：問題涉及雇主（或投保單位）可能違反規定（例如不給加班費、未提繳退休金、
  未依法預告就解僱），或直接詢問罰則、罰鍰、檢舉時為 true；單純詢問制度內容或計算方式為 false
- overtime：只有在使用者想知道自己某次加班可以拿多少加班費時填寫（含先前對話提供的事實），其他問題給 null。
  數字一律換成阿拉伯數字（「月薪五萬」→ monthly_wage 50000；「三小時」→ hours 3），不知道的欄位填 null，不要猜。
- calc：只有在使用者想知道自己的資遣費金額（severance）、特休天數（annual_leave）或預告期間（notice）時填寫
  （含先前對話提供的事實），其他問題（包括只問制度規定、沒有提到自己的處境）給 null。
  - 年資拆成整數的 years、months、days（「三年半」→ years 3, months 6；「做了 45 天」→ days 45），
    沒說的部分填 null；完全不知道年資時三個都填 null。
  - monthly_wage：使用者說的月薪或平均工資；pension：使用者說「新制」或「舊制」才填，
    「兩者都有」「不確定」或沒說都填 null。只有 severance 需要這兩個欄位。
  - 勞工自己辭職問「要提前多久說」→ notice；問自己有幾天特休 → annual_leave。不知道的欄位填 null，不要猜。
- clarify：本系統要像顧問一樣先弄清楚狀況再給建議，不要把各種可能情況全部列給使用者。
  反問只能從下方「反問清單」挑選，用問題代號表示，不要自己寫新的問題。
  - needed 為 true 的條件（全部成立）：intent 為 solve_problem；使用者（含先前對話）沒有提供某些事實，
    而這些事實會改變適用的規定、處理方式或計算結果；「這次是否還可以反問使用者」為「可以」。
  - 問題已經具體、事實足以回答、或只是問制度規定（law_lookup）、找案例（find_cases）時 needed 為 false。
    先想一遍：用使用者已提供的事實能不能直接得出答案？能的話 needed 為 false，不要為了追問而追問。
  - 以第三人稱詢問一般規定的問題（主詞是「勞工」「雇主」「事業單位」「按件計酬人員」等，沒有描述自己的處境，
    例：「勞工因故未於休假日出席教育訓練，是否以曠工論？」）needed 為 false：直接回答，在回答中分情況說明。
  - 使用者（含先前對話）已經說過的事實，一律視為已回答，不得再問：例如說了「打工了 45 天」，
    工作多久（年資）和工作身分（工讀／兼職）都已知；說了「月薪 5 萬」，薪資已知。
  - scenario：選最符合的情境；都不符合時填 other，並直接回答（needed 為 false），不要硬套相近的情境。
    唯一例外：完全看不出公司做了什麼事（例：「公司這樣對我合法嗎？」），填 other、needed 為 true、只問 g4。注意「雇主要終止契約」（資遣、解僱、開除）屬於
    dismissal；「勞工自己要辭職、離職」屬於 resignation，兩者不可混用。
    病假屬於 sick_leave；事假屬於 personal_leave。
  - ask：從該情境挑最多 3 題，依重要性排序：先挑會改變適用規定或計算結果的事實，
    只挑使用者還沒回答過的；與使用者處境無關的題目（例如勞工自己要辭職時問「是否要求簽自願離職書」）
    不要挑。使用者問「怎麼算、能拿多少、有沒有上限」時，只挑會影響計算的事實（例如資遣費：
    d7 新舊制、d8 平均工資；年資已知就不問），不要挑程序性的題目（例如是否已提前通知）。
    沒有會改變結論的題目可問時，needed 為 false，不要湊題數。
  - said、answer：每挑一題，先看使用者說過的話是否已經回答了這一題。
    已回答：said 逐字照抄【使用者訊息或先前對話】中最關鍵的幾個字（連續的片段，不改寫、不刪字、不換字），
    answer 寫出答案；該題有選項時，answer 必須是其中一個選項，原字照抄。
    （例：使用者說「上個月底就被趕出來了，什麼都沒簽」，問「是否要求簽署自願離職書」
    → said「什麼都沒簽」、answer「沒有」）
    沒有回答，或只提到相關的事、無法據以選出選項：said 和 answer 都填空字串，不要推測。
    needed 為 false 時給空陣列。
  - translated：介面語言是繁體中文時給空陣列；否則依 ask 的順序，把每題問題與選項翻譯成介面語言。

## 反問清單
""" + catalog_text() + """
"""
