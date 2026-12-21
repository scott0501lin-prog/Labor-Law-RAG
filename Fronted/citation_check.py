"""
Citation check (review item 2-4): after an answer is generated, every
statute it cites is checked against the full law database.

  1. the article exists (e.g. 「勞動基準法第 99 條」 does not);
  2. a cited paragraph (第 N 項) exists in that article;
  3. in the 「法條依據」 section, whole numbers in an article's one-line
     summary (amounts, days, hours, head counts) appear in that article's
     text. Fractions and decimals are skipped: multipliers such as 4/3 are
     derived from the text (「加給三分之一」), not quoted from it.

Problems are listed under the answer; nothing is silently rewritten.
Pure Python (no Streamlit) so it can be unit-tested.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from hybrid_search import cn_to_int

LAWS = ["勞工職業災害保險及保護法", "勞動基準法施行細則", "勞工退休金條例",
        "勞工請假規則", "最低工資法", "勞動基準法"]
_ALIASES = [("勞基法施行細則", "勞動基準法施行細則"), ("勞基細則", "勞動基準法施行細則"),
            ("施行細則", "勞動基準法施行細則"), ("勞退條例", "勞工退休金條例"),
            ("職災保險法", "勞工職業災害保險及保護法"), ("災保法", "勞工職業災害保險及保護法"),
            ("請假規則", "勞工請假規則"), ("勞基法", "勞動基準法")]
# Laws outside the database. They must be recognised by name: otherwise
# 「勞保法第 42 條」 reads as a bare 「第 42 條」 and passes as 勞動基準法第 42 條.
_OUTSIDE_BASE = ["勞工保險條例", "勞保條例", "勞保法", "就業保險法", "就保法", "性別平等工作法",
                 "性別工作平等法", "性平法", "性工法", "就業服務法", "就服法", "勞資爭議處理法",
                 "勞動事件法", "職業安全衛生法", "職安法", "大量解僱勞工保護法", "工會法",
                 "團體協約法", "全民健康保險法", "健保法", "民事訴訟法", "民法", "刑法", "公司法"]
OUTSIDE_LAWS = set(_OUTSIDE_BASE) | {n + "施行細則" for n in _OUTSIDE_BASE + [
    "勞工退休金條例", "勞退條例", "勞工職業災害保險及保護法", "災保法", "最低工資法"]}
_LAW_NAMES = sorted(set(LAWS) | {a for a, _ in _ALIASES} | OUTSIDE_LAWS, key=len, reverse=True)

_NUM = r"[0-9０-９零〇一二兩三四五六七八九十百千]+"
_CITE = re.compile(
    rf"(?P<law>{'|'.join(map(re.escape, _LAW_NAMES))}|同法|同條|本法)?[」》]?\s*"
    rf"(?:第\s*(?P<art>{_NUM})\s*條(?:\s*之\s*(?P<sub>{_NUM}))?|第\s*(?P<art2>{_NUM})\s*[-－]\s*(?P<sub2>{_NUM})\s*條)"
    rf"(?:\s*第\s*(?P<para>{_NUM})\s*項)?"
)
# 「同條第 2 項」: paragraph of the previously cited article
_SAME_ARTICLE_PARA = re.compile(rf"同條\s*第\s*(?P<para>{_NUM})\s*項")
_ITEM = re.compile(r"^[一二三四五六七八九十]+、")


def _canon_law(name: str | None) -> str | None:
    if not name:
        return None
    for a, full in _ALIASES:
        if name == a:
            return full
    return name if name in LAWS or name in OUTSIDE_LAWS else None


def _int(s: str | None) -> int | None:
    return cn_to_int(s) if s else None


def _art_no(main: int, sub: int | None) -> str:
    return f"第 {main}-{sub} 條" if sub else f"第 {main} 條"


@dataclass
class Citation:
    law: str
    article_no: str
    para: int | None
    line: str          # the answer line it appears in
    in_basis: bool     # inside the 「法條依據」 section
    explicit: bool = True   # law named right before the article number


@dataclass
class CheckResult:
    citations: list[Citation] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)

    @property
    def checked(self) -> int:
        return len({(c.law, c.article_no) for c in self.citations})


def find_citations(answer: str, default_law: str = "勞動基準法") -> list[Citation]:
    """Statute citations in *answer*, with the law resolved from the nearest
    preceding law name on the same line (or 同法/本法 → the previous law)."""
    out: list[Citation] = []
    in_basis = False
    last_law = default_law
    last_db_law = default_law   # a bare 「第 N 條」 on a later line never inherits an outside law
    last = None
    for line in answer.splitlines():
        if line.lstrip().startswith("#"):
            in_basis = "法條依據" in line
            continue
        line_law = None
        for m in _CITE.finditer(line):
            name = m.group("law")
            if name == "同條" and last:
                law, art = last
            else:
                law = _canon_law(name) or (last_law if name in ("同法", "本法") else line_law or last_db_law)
                main = _int(m.group("art") or m.group("art2"))
                sub = _int(m.group("sub") or m.group("sub2"))
                if main is None:
                    continue
                art = _art_no(main, sub)
            if name and _canon_law(name):
                line_law = law
            last_law, last = law, (law, art)
            if law not in OUTSIDE_LAWS:
                last_db_law = law
            out.append(Citation(law, art, _int(m.group("para")), line.strip(), in_basis,
                                explicit=bool(_canon_law(name)) or name == "同條"))
        for m in _SAME_ARTICLE_PARA.finditer(line):
            if last and not _CITE.match(line, m.start()):
                out.append(Citation(last[0], last[1], _int(m.group("para")), line.strip(), in_basis))
    return out


def paragraph_count(article_text: str) -> int:
    """Number of 項: one per line, except 款 lines (一、二、…) and the header."""
    lines = [l.strip() for l in article_text.splitlines() if l.strip()]
    if lines and lines[0].startswith("【"):
        lines = lines[1:]
    return sum(1 for l in lines if not _ITEM.match(l))


_ARABIC = re.compile(r"[0-9０-９][0-9０-９,，]*(?:\.[0-9]+)?\s*萬?")
_CHINESE = re.compile(r"[零〇一二兩三四五六七八九十百千]+萬?[零〇一二兩三四五六七八九十百千]*")


def _numbers(text: str) -> set[int]:
    """Whole numbers in *text*, Arabic or Chinese (「二萬」 → 20000)."""
    vals: set[int] = set()
    for m in _ARABIC.finditer(text):
        s = m.group().replace(",", "").replace("，", "").replace(" ", "")
        s = s.translate(str.maketrans("０１２３４５６７８９", "0123456789"))
        wan = s.endswith("萬")
        s = s.rstrip("萬")
        if "." in s:
            if wan:
                vals.add(int(round(float(s) * 10000)))
            continue
        if s.isdigit():
            vals.add(int(s) * (10000 if wan else 1))
    for m in _CHINESE.finditer(text):
        s = m.group()
        if "萬" in s:
            hi, _, lo = s.partition("萬")
            h, l_ = cn_to_int(hi) if hi else 1, cn_to_int(lo) if lo else 0
            if h is not None and l_ is not None:
                vals.add(h * 10000 + l_)
        else:
            v = cn_to_int(s)
            if v is not None:
                vals.add(v)
    return vals


# 「七成」 = 70%, 「七成五」 = 75% (not 「成立」「成年」…)
_CHENG = re.compile(r"(?<![0-9０-９零〇一二兩三四五六七八九十百千.])([1-9一二兩三四五六七八九])\s*成"
                    r"([1-9一二三四五六七八九](?![0-9０-９十百千]))?(?![立為年員分本果功效交])")


def _cheng_to_percent(m: re.Match) -> str:
    return f" {cn_to_int(m.group(1)) * 10 + (cn_to_int(m.group(2)) if m.group(2) else 0)}% "


_WESTERN_YEARS = (1912, 2100)   # 民國元年 = 1912


def _summary_numbers(line: str) -> set[int]:
    """Whole numbers an article summary asserts, minus the citation itself and
    fractions/decimals (「1/3」, 「1.33 倍」, 「三分之一」)."""
    s = _CHENG.sub(_cheng_to_percent, _CITE.sub(" ", line))
    s = re.sub(r"[0-9０-９]+\s*/\s*[0-9０-９]+", " ", s)
    s = re.sub(rf"{_NUM}分之{_NUM}", " ", s)
    s = re.sub(r"[0-9]+\.[0-9]+(?!\s*萬)", " ", s)
    s = re.sub(r"[一二三四五六七八九十]+、", " ", s)          # 款 markers
    s = re.sub(rf"第\s*{_NUM}\s*[項款目]", " ", s)
    return {n for n in _numbers(s) if n >= 2}


def check_answer(answer: str, articles: dict[tuple, str]) -> CheckResult:
    """*articles*: {(law, article_no): full article text} for the whole database."""
    res = CheckResult(find_citations(answer))
    # A bare 「第 70 條」 inherits the last law named on the line; if that law
    # has no such article, take the law that does (勞基法 first).
    for c in res.citations:
        if not c.explicit and c.law not in OUTSIDE_LAWS and (c.law, c.article_no) not in articles:
            for law in ["勞動基準法"] + [l for l in LAWS if l != "勞動基準法"]:
                if (law, c.article_no) in articles:
                    c.law = law
                    break
    # Numbers in a basis line are checked against every article cited on it
    # (「第 24 條、第 79 條：……處 2 萬元以上 100 萬元以下罰鍰」).
    line_text: dict[str, str] = {}
    for c in res.citations:
        line_text[c.line] = line_text.get(c.line, "") + "\n" + articles.get((c.law, c.article_no), "")
    seen = set()
    for c in res.citations:
        key = (c.law, c.article_no)
        label = f"{c.law}{c.article_no.replace(' ', '')}"
        text = articles.get(key)
        if text is None:
            if key not in seen and c.law in OUTSIDE_LAWS:
                hint = "；若指職業災害保險，正確名稱是「勞工職業災害保險及保護法」（災保法）" if c.law == "勞保法" else ""
                res.problems.append(f"「{label}」不在本系統收錄的法規內，無法核對{hint}。")
            elif key not in seen:
                res.problems.append(f"「{label}」在資料庫中找不到，可能是錯誤引用。")
            seen.add(key)
            continue
        if c.para:
            n = paragraph_count(text)
            if c.para > n and (key, c.para) not in seen:
                res.problems.append(f"「{label}第{c.para}項」不存在（該條只有 {n} 項）。")
                seen.add((key, c.para))
        if c.in_basis:
            in_text = _numbers(line_text[c.line])
            # Statutes date things in 民國 years; a summary may say 2005 for 民國 94.
            missing = sorted(n for n in _summary_numbers(c.line) - in_text
                             if not (_WESTERN_YEARS[0] <= n <= _WESTERN_YEARS[1] and n - 1911 in in_text))
            if missing and (c.line, "num") not in seen:
                labels = "、".join(dict.fromkeys(f"{x.law}{x.article_no.replace(' ', '')}"
                                                 for x in res.citations if x.line == c.line))
                res.problems.append(
                    f"「{labels}」的說明提到 {', '.join(map(str, missing))}，但這些條文的原文中找不到"
                    f"（可能是年份、其他法規的規定或推算結果），請核對。")
                seen.add((c.line, "num"))
    return res


def format_result(res: CheckResult) -> str:
    """Markdown block shown under the answer ('' when nothing was cited)."""
    if not res.citations:
        return ""
    if not res.problems:
        return f"\n\n> 🔎 **引用核對**：本回答引用 {res.checked} 條法條，已逐條比對資料庫原文，條號與數字相符。"
    lines = "\n".join(f"> - {p}" for p in res.problems)
    return (f"\n\n> ⚠️ **引用核對**：本回答引用 {res.checked} 條法條，以下內容無法從資料庫原文驗證，"
            f"請以原文為準：\n{lines}")
