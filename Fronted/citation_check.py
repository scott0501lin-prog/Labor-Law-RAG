"""
引用驗證（覆核書第二節步驟 9、第 2 點(4)）

檢查 AI 回答中引用的「法規名稱＋條號」是否存在於資料庫（backend/data/*.json）。
只做「存在性」檢查；引用內容與原文是否一致列為進階項目，不在此處理。

回傳格式（與前端約定，見 todo.md 第 16 項）：
    {
      "valid":        [{"law": "勞動基準法", "article": "24", "text": "勞動基準法第 24 條"}],
      "invalid":      [...],   # 法規在資料庫中，但條號不存在 → 很可能是 AI 編造
      "unverifiable": [...],   # 法規不在資料庫範圍，無法驗證
    }
"""
from __future__ import annotations

import json
import os
import re
from functools import lru_cache

_DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "backend", "data")
_DB_FILES = ["labor_law_cleaned.json", "labor_law_rules_cleaned.json", "gender_equality_law.json"]

# 簡稱 → 全名（資料庫內的法規）
_ALIASES = {
    "勞動基準法施行細則": "勞動基準法施行細則",
    "勞基法施行細則": "勞動基準法施行細則",
    "施行細則": "勞動基準法施行細則",
    "勞動基準法": "勞動基準法",
    "勞基法": "勞動基準法",
    "性別平等工作法": "性別平等工作法",
    "性別工作平等法": "性別平等工作法",
    "性工法": "性別平等工作法",
    "性平法": "性別平等工作法",
}
# 常見但不在資料庫的法規（辨識後列為「無法驗證」）
_OTHER_LAWS = [
    "勞工職業災害保險及保護法", "職業災害勞工保護法", "勞工保險條例", "勞工退休金條例",
    "勞資爭議處理法", "職業安全衛生法", "就業服務法", "大量解僱勞工保護法", "最低工資法",
    "就業保險法", "工會法", "團體協約法", "勞動事件法", "民事訴訟法", "公司法", "民法", "刑法",
]
_DEFAULT_LAW = "勞動基準法"

_LAW_NAMES = sorted(list(_ALIASES) + _OTHER_LAWS, key=len, reverse=True)  # 長的先比對
_NUM = r"[0-9０-９一二三四五六七八九十百零〇]+"
_ONE = rf"{_NUM}(?:\s*[-－]\s*{_NUM})?(?:\s*條\s*之\s*{_NUM})?"
_CITE = re.compile(
    rf"(?P<law>{'|'.join(map(re.escape, _LAW_NAMES))})?\s*"
    rf"第\s*(?P<nums>{_ONE}(?:\s*[、，,及和與]\s*(?:第\s*)?{_ONE})*)\s*條"
    rf"(?:\s*之\s*(?P<zhi>{_NUM}))?"
)
_SPLIT = re.compile(rf"{_ONE}")

_ZH_DIGIT = {"零": 0, "〇": 0, "一": 1, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}


def _to_int(s: str) -> int | None:
    s = s.strip().translate(str.maketrans("０１２３４５６７８９", "0123456789"))
    if s.isdigit():
        return int(s)
    total, cur = 0, 0
    for ch in s:
        if ch in _ZH_DIGIT:
            cur = _ZH_DIGIT[ch]
        elif ch == "十":
            total += (cur or 1) * 10
            cur = 0
        elif ch == "百":
            total += (cur or 1) * 100
            cur = 0
        else:
            return None
    return total + cur


def _norm_article(raw: str, zhi: str | None = None) -> str | None:
    """'24' / '二十四' / '84-1' / '84條之1' → '24' / '84-1'"""
    m = re.match(rf"\s*({_NUM})(?:\s*[-－]\s*({_NUM})|\s*條\s*之\s*({_NUM}))?", raw)
    if not m:
        return None
    main = _to_int(m.group(1))
    sub = m.group(2) or m.group(3) or zhi
    if main is None:
        return None
    if sub:
        sub_i = _to_int(sub)
        return f"{main}-{sub_i}" if sub_i is not None else None
    return str(main)


@lru_cache(maxsize=1)
def _load_db() -> dict[str, set[str]]:
    db: dict[str, set[str]] = {}
    for fn in _DB_FILES:
        path = os.path.join(_DATA_DIR, fn)
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8") as f:
            for item in json.load(f):
                art = _norm_article(item.get("article_no", "").replace("第", "").replace("條", ""))
                if art:
                    db.setdefault(item.get("source", ""), set()).add(art)
    return db


def check_citations(answer: str) -> dict:
    """找出回答中的法條引用並分類。未寫法規名稱的條號，沿用前文最近提到的法規（預設勞動基準法）。"""
    db = _load_db()
    result = {"valid": [], "invalid": [], "unverifiable": []}
    seen = set()
    context_law = _DEFAULT_LAW
    for m in _CITE.finditer(answer):
        raw_law = m.group("law")
        law = _ALIASES.get(raw_law, raw_law) if raw_law else context_law
        if raw_law:
            context_law = law
        nums = m.group("nums")
        parts = _SPLIT.findall(nums)
        for i, p in enumerate(parts):
            zhi = m.group("zhi") if i == len(parts) - 1 else None
            art = _norm_article(p, zhi)
            if art is None or (law, art) in seen:
                continue
            seen.add((law, art))
            entry = {"law": law, "article": art, "text": f"{law}第 {art} 條"}
            if law not in db:
                result["unverifiable"].append(entry)
            elif art in db[law]:
                result["valid"].append(entry)
            else:
                result["invalid"].append(entry)
    return result


def mark_invalid(answer: str, citations: dict) -> str:
    """在回答內文中，把資料庫找不到的條號後面加上 ⚠️ 標記。"""
    bad = {(c["law"], c["article"]) for c in citations.get("invalid", [])}
    if not bad:
        return answer
    out, last, context_law = [], 0, _DEFAULT_LAW
    for m in _CITE.finditer(answer):
        raw_law = m.group("law")
        law = _ALIASES.get(raw_law, raw_law) if raw_law else context_law
        if raw_law:
            context_law = law
        parts = _SPLIT.findall(m.group("nums"))
        flagged = any(
            (law, _norm_article(p, m.group("zhi") if i == len(parts) - 1 else None)) in bad
            for i, p in enumerate(parts)
        )
        if flagged:
            out.append(answer[last:m.end()] + " ⚠️")
            last = m.end()
    out.append(answer[last:])
    return "".join(out)


if __name__ == "__main__":
    sample = (
        "依勞動基準法第 24 條、第32條及第三十六條，休息日加班…；"
        "勞基法第999條規定…；施行細則第20-1條；第84條之1；"
        "勞工保險條例第20條；性別平等工作法第 15 條。"
    )
    r = check_citations(sample)
    for k, v in r.items():
        print(k, [c["text"] for c in v])
    print(mark_invalid(sample, r))
