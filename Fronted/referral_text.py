# Fixed referral / disclaimer text appended after every RAG answer.
# Verified 2026-11: 1955 (勞動部, 24h, toll-free); 法扶 412-8518 (mobile: 02-412-8518)
# and https://www.laf.org.tw/ ; 勞動部 https://www.mol.gov.tw/ ;
# 臺北市勞動局 https://bola.gov.taipei/ . Re-check before changing.

REFERRAL_BLOCK = """

---
> ⚠️ **本回答僅供參考，不構成法律意見。**
>
> 如需進一步諮詢，可洽以下管道：
> - **1955 勞工諮詢申訴專線**：📞 **1955**（24 小時全年無休，免付費）
> - **勞動部**：🌐 https://www.mol.gov.tw/
> - **各縣市政府勞工局（處）**：可申請勞資爭議調解或檢舉違法（例：臺北市勞動局 🌐 https://bola.gov.taipei/ ）
> - **法律扶助基金會**：📞 **412-8518**（手機請加 02）🌐 https://www.laf.org.tw/
"""


# ── 前端轉介元件用（組員 commit 55e5f06；2026-12-04 整合時查證並修正）────────
# 名稱走 i18n（key：ref_<id>_name），電話與網址不翻譯。
# out_only=True：只在「超出範圍」時顯示；city_only=True：只在問句提到該城市時顯示並排最前面
# （城市判斷：search_backend.detect_city）。
# 查證：1955、勞動部、臺北市勞動局、法扶（412-8518，手機加 02）見上方；
#   新北市政府「勞工局聯絡資訊」頁、高雄市政府勞工局、臺中市政府勞工局網站皆已連線確認；
#   桃園市政府勞動局網址無法確認（lab.tycg.gov.tw 無法連線），改列勞動部公布的電話 03-332-2101。
REFERRAL_CONTACTS = [
    {"id": "lawyer",    "phone": None,          "url": None, "out_only": True},
    {"id": "1955",      "phone": "1955",        "url": None},
    {"id": "mol",       "phone": None,          "url": "https://www.mol.gov.tw/"},
    {"id": "tpe",       "phone": None,          "url": "https://bola.gov.taipei/"},
    {"id": "ntpc",      "phone": None,          "url": "https://www.ntpc.gov.tw/ch/home.jsp?id=1cc8be79ad8046ae"},
    {"id": "laf",       "phone": "02-412-8518", "url": "https://www.laf.org.tw/"},
    {"id": "kaohsiung", "phone": None,          "url": "https://labor.kcg.gov.tw/",          "city_only": True},
    {"id": "taichung",  "phone": None,          "url": "https://www.labor.taichung.gov.tw/", "city_only": True},
    {"id": "taoyuan",   "phone": "03-332-2101", "url": None,                                 "city_only": True},
]
