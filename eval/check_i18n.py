"""
檢查介面多語系是否完整。

1. 列出每種語言相對於「繁體中文」缺少的 key。
2. 列出 Fronted/app.py 中 st.* 介面呼叫裡仍寫死的中文字串。

用法：python eval/check_i18n.py   （有缺漏時 exit code = 1）
"""
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FRONT = os.path.join(ROOT, "Fronted")
sys.path.insert(0, FRONT)

import i18n  # noqa: E402

CJK = re.compile(r"[一-鿿]")
# 只檢查會顯示在畫面上的 st.* 呼叫（含 st.sidebar.*、col.* 不在此列）
UI_CALL = re.compile(r"\bst\.(?:sidebar\.)?(markdown|write|button|info|warning|error|success|caption|title|header|subheader|text_input|text_area|number_input|selectbox|radio|toast|spinner|expander|tabs|form_submit_button|chat_input)\s*\(")
# 開發用、刻意不翻譯的字串
ALLOW = ("Language / 語言", "重啟介面", "重新載入程式碼", "Chroma 索引載入失敗")


def missing_keys():
    base = set(i18n.UI["繁體中文"])
    out = {}
    for lang in i18n.LANGUAGES:
        miss = sorted(base - set(i18n.UI.get(lang, {})))
        if miss:
            out[lang] = miss
    return out


def hardcoded_strings():
    hits = []
    with open(os.path.join(FRONT, "app.py"), encoding="utf-8") as f:
        for no, line in enumerate(f, 1):
            s = line.strip()
            if s.startswith("#") or not UI_CALL.search(line):
                continue
            if CJK.search(line) and not any(a in line for a in ALLOW):
                hits.append((no, s[:110]))
    return hits


def main():
    miss = missing_keys()
    hard = hardcoded_strings()
    total_keys = len(i18n.UI["繁體中文"])
    print(f"== 翻譯缺漏（基準：繁體中文 {total_keys} 個 key）==")
    if not miss:
        print("  ✅ 全部語言完整")
    for lang, keys in miss.items():
        print(f"  ❌ {lang}: 缺 {len(keys)} 個 → {', '.join(keys)}")
    print("\n== app.py 寫死的中文 ==")
    if not hard:
        print("  ✅ 沒有")
    for no, s in hard:
        print(f"  ❌ app.py:{no}  {s}")
    sys.exit(1 if (miss or hard) else 0)


if __name__ == "__main__":
    main()
