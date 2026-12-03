# Fixed referral / disclaimer text appended after every RAG answer.
# TODO items: verify all phone numbers and URLs on official websites before publishing.

REFERRAL_BLOCK = """

---
> ⚠️ **本回答僅供參考，不構成法律意見。**
>
> 如需進一步諮詢，可洽以下管道：
> - **1955 勞工諮詢專線**：📞 **1955**（TODO：24小時全年無休，完全免費）
> - **勞動部**：🌐 TODO：https://www.mol.gov.tw/
> - **各縣市勞工局／勞動局**：🌐 TODO：台北勞動局 : https://bola.gov.taipei/
新北市勞工局 : https://www.ntpc.gov.tw/ch/home.jsp?id=1cc8be79ad8046ae
> - **法律扶助基金會**：📞 TODO：電話 0809090999 🌐 TODO：https://0809090999.com.tw/
"""

# Prepended before REFERRAL_BLOCK when the topic falls outside labor law scope.
OUT_OF_SCOPE_NOTE = "\n> ⚠️ **此問題超出本系統範圍**（本系統僅涵蓋台灣勞動基準法及相關施行細則）。\n"


# ── 前端固定版面用（todo 第 5 項）────────────────────────────────────────────
# 名稱與說明走 i18n（key：ref_<id>_name / ref_<id>_note），電話與網址不翻譯。
# TODO：發布前到官方網站確認所有電話與網址（沿用上方 REFERRAL_BLOCK 的資料）。
# out_only=True：只在「超出範圍」時顯示。
REFERRAL_CONTACTS = [
    {"id": "lawyer", "phone": None,         "url": None, "out_only": True},
    {"id": "1955",  "phone": "1955",       "url": None},
    {"id": "mol",   "phone": None,         "url": "https://www.mol.gov.tw/"},
    {"id": "tpe",   "phone": None,         "url": "https://bola.gov.taipei/"},
    {"id": "ntpc",  "phone": None,         "url": "https://www.ntpc.gov.tw/ch/home.jsp?id=1cc8be79ad8046ae"},
    {"id": "laf",   "phone": "0809090999", "url": "https://0809090999.com.tw/"},
    # city_only=True：只在問句提到該城市時出現（search_backend.detect_city），並排在最前面。
    # TODO：發布前確認以下網址（依各市政府勞工／勞動局官網）。
    {"id": "kaohsiung", "phone": None, "url": "https://labor.kcg.gov.tw/", "city_only": True},
    {"id": "taichung",  "phone": None, "url": "https://www.labor.taichung.gov.tw/", "city_only": True},
    {"id": "taoyuan",   "phone": None, "url": "https://lab.tycg.gov.tw/", "city_only": True},
]
