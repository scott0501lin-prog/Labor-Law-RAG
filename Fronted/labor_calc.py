"""
Severance pay, annual leave days and notice periods computed in code, so the
same facts always give the same numbers (same reason as overtime_calc.py).

Rules (examples reproduced in tests/test_labor_calc.py):
- 資遣費 新制 (勞工退休金條例 §12 I): ½ month of average wage per year of
  service; part of a year pro rata; at most 6 months. Months/days are converted
  as 勞動部's example does: 3 年 6 個月 15 日 → 3 + 6.5/12 年.
- 資遣費 舊制 (勞動基準法 §17 I): 1 month of average wage per year; remaining
  months pro rata; 未滿一個月者以一個月計 (3 年 6 個月 15 日 → 3 年 7 個月). No cap.
  勞動部 example (平均工資 30,000, 3 年 6 個月 15 日): 新制 53,125 元, 舊制 107,500 元.
- 特別休假 (勞動基準法 §38 I, 2017 amendment): 6 months 3 days, 1 year 7,
  2 years 10, 3–4 years 14, 5–9 years 15, 10 years 16, +1 per further year,
  capped at 30 (24 years). Matches 勞動部's table 「附圖-特別休假日數」.
- 預告期間 (勞動基準法 §16 I): 3 months–1 year 10 days, 1–3 years 20 days,
  3 years or more 30 days. Under 3 months the law sets no period. A worker
  resigning from an indefinite contract follows the same periods (§15 II).
Mixed 新舊制 tenure (§11 勞工退休金條例) needs the years under each system and
is not computed: the functions return None and the model explains the rule.
Pure Python, no Streamlit, so it can be unit-tested.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction

CALC_TYPES = ("severance", "annual_leave", "notice")
_PENSION_ALIASES = {"新制": "新制", "勞退新制": "新制", "舊制": "舊制", "勞基法舊制": "舊制"}

AVG_WAGE_NOTE = ("平均工資指離職前 6 個月工資總額 ÷ 該期間總日數（勞動基準法第 2 條第 4 款），"
                 "含經常性給與（例如加班費、全勤獎金）；這裡以使用者提供的月薪估算")


@dataclass
class CalcResult:
    title: str
    facts: list[str] = field(default_factory=list)
    lines: list[str] = field(default_factory=list)
    result: str = ""
    warnings: list[str] = field(default_factory=list)
    basis: list[str] = field(default_factory=list)

    def as_prompt(self) -> str:
        out = [f"【試算結果】（由程式依下列規則計算，回答時直接使用這些數字，不要自行重算）",
               f"- 項目：{self.title}"]
        out += [f"- {f}" for f in self.facts]
        out += [f"- {l}" for l in self.lines]
        out.append(f"- 結果：{self.result}")
        out += [f"- 注意：{w}" for w in self.warnings]
        out.append(f"- 依據：{'；'.join(self.basis)}")
        return "\n".join(out)


def _int(x) -> int | None:
    if x is None or x == "":
        return 0
    try:
        f = Fraction(str(x))
    except (TypeError, ValueError, ZeroDivisionError):
        return None
    if f < 0 or f.denominator != 1:
        return None
    return int(f)


def tenure(years=None, months=None, days=None) -> tuple[int, int, int] | None:
    """(years, months, days), normalised (12 months → 1 year; days < 30 kept as
    given, ≥ 30 days carried into months). None when nothing usable was given."""
    y, m, d = _int(years), _int(months), _int(days)
    if None in (y, m, d) or (y, m, d) == (0, 0, 0):
        return None
    m += d // 30
    d %= 30
    y += m // 12
    m %= 12
    return y, m, d


def _fmt_tenure(t: tuple[int, int, int]) -> str:
    y, m, d = t
    parts = [f"{y} 年" if y else "", f"{m} 個月" if m else "", f"{d} 日" if d else ""]
    return " ".join(p for p in parts if p) or "0"


def _money(x) -> int:
    return int(Fraction(x) + Fraction(1, 2))   # round half up


def _fmt_units(x: Fraction) -> str:
    return f"{float(x):.4f}".rstrip("0").rstrip(".")


def normalize_pension(s) -> str | None:
    return _PENSION_ALIASES.get(str(s).strip()) if s else None


def severance_pay(t: tuple[int, int, int] | None, avg_wage, pension) -> CalcResult | None:
    """None when tenure, wage or the pension system (新制／舊制) is missing."""
    plan = normalize_pension(pension)
    if t is None or plan is None:
        return None
    try:
        w = Fraction(str(avg_wage))
    except (TypeError, ValueError, ZeroDivisionError):
        return None
    if w <= 0:
        return None
    y, m, d = t
    r = CalcResult(f"資遣費（{plan}）",
                   facts=[f"年資：{_fmt_tenure(t)}", f"平均工資：每月約 {_money(w):,} 元（{AVG_WAGE_NOTE}）"])
    if plan == "新制":
        years = y + (m + Fraction(d, 30)) / 12
        units = years / 2
        r.lines.append(f"基數：每滿 1 年給 1/2 個月，未滿 1 年按比例 → ({y} + {_fmt_units((m + Fraction(d, 30)) / 12)}) 年 × 1/2"
                       f" ≈ {_fmt_units(units)} 個月")
        if units > 6:
            r.lines.append(f"超過上限，以 6 個月計（原為 {_fmt_units(units)} 個月）")
            units = Fraction(6)
        r.basis.append("勞工退休金條例第 12 條第 1 項")
    else:
        mm = m + (1 if d else 0)                 # 未滿一個月者以一個月計
        yy, mm = y + mm // 12, mm % 12
        units = yy + Fraction(mm, 12)
        r.lines.append(f"基數：每滿 1 年給 1 個月，剩餘月數按比例，未滿 1 個月以 1 個月計 → "
                       f"{yy} 年 {mm} 個月 = {_fmt_units(units)} 個月")
        r.basis.append("勞動基準法第 17 條第 1 項")
    amt = units * w
    r.lines.append(f"金額：{_fmt_units(units)} × {_money(w):,} ≈ {_money(amt):,} 元")
    r.result = f"約新臺幣 {_money(amt):,} 元（四捨五入至元）"
    r.warnings.append("資遣費限於雇主依勞動基準法第 11 條、第 13 條但書、第 20 條終止契約，或勞工依第 14 條終止契約等情形；"
                      "勞工自請離職或依第 12 條被解僱沒有資遣費。")
    r.warnings.append("雇主應於終止勞動契約後 30 日內發給（勞工退休金條例第 12 條第 2 項／勞動基準法第 17 條第 2 項）。")
    return r


def annual_leave_days(t: tuple[int, int, int] | None) -> CalcResult | None:
    if t is None:
        return None
    y, m, _ = t
    if y == 0 and m < 6:
        days, tier = 0, "未滿 6 個月"
    elif y == 0:
        days, tier = 3, "滿 6 個月未滿 1 年"
    elif y == 1:
        days, tier = 7, "滿 1 年未滿 2 年"
    elif y == 2:
        days, tier = 10, "滿 2 年未滿 3 年"
    elif y < 5:
        days, tier = 14, "滿 3 年未滿 5 年"
    elif y < 10:
        days, tier = 15, "滿 5 年未滿 10 年"
    else:
        days, tier = min(30, 15 + (y - 9)), f"滿 {y} 年"
    r = CalcResult("特別休假日數", facts=[f"年資：{_fmt_tenure(t)}"])
    if days:
        r.lines.append(f"年資級距：{tier} → {days} 日")
        if y >= 10:
            r.lines.append(f"算法：滿 5 年未滿 10 年每年 15 日；滿 10 年為 16 日，之後每滿 1 年再加 1 日 → "
                           f"滿 {y} 年為 16 + ({y} − 10) = {16 + y - 10} 日"
                           + ("，超過上限以 30 日計" if 16 + y - 10 > 30 else "")
                           + "（加至 30 日為止，滿 24 年即達 30 日）")
        r.result = f"這一個年資週年期間可請特別休假 {days} 日"
    else:
        r.result = "年資未滿 6 個月，依法尚無特別休假"
    r.warnings.append("特休日期由勞工排定，雇主基於急迫需求或勞工個人因素得與他方協商調整；年度終結或契約終止而未休的日數，"
                      "雇主應發給工資（勞動基準法第 38 條第 2、4 項）。")
    r.basis.append("勞動基準法第 38 條第 1 項")
    return r


def notice_period(t: tuple[int, int, int] | None, by_worker: bool = False) -> CalcResult | None:
    """*by_worker*: the worker resigns (§15 II applies §16 I's periods) instead
    of the employer terminating; the 謀職假 and 預告工資 rules (§16 II, III) are
    the employer's side only and are left out."""
    if t is None:
        return None
    y, m, _ = t
    who = "勞工自請離職" if by_worker else "雇主終止契約"
    r = CalcResult(f"預告期間（{who}）", facts=[f"年資：{_fmt_tenure(t)}"])
    if y == 0 and m < 3:
        r.result = "年資未滿 3 個月，勞動基準法未規定預告期間（可依勞動契約或工作規則的約定，但不得顯失公平）"
    else:
        days = 10 if y == 0 else 20 if y < 3 else 30
        tier = "滿 3 個月未滿 1 年" if y == 0 else "滿 1 年未滿 3 年" if y < 3 else "滿 3 年以上"
        r.lines.append(f"年資級距：{tier} → {days} 日前預告")
        if by_worker:
            r.result = f"勞工應於 {days} 日前預告雇主"
            r.warnings.append("這是不定期契約的規定；定期契約另依勞動基準法第 15 條第 1 項等規定。")
        else:
            r.result = f"雇主應於 {days} 日前預告"
            r.warnings.append("雇主未依期間預告而終止契約，應給付預告期間的工資（勞動基準法第 16 條第 3 項）；"
                              "勞工接到預告後可請謀職假，每星期不超過 2 日的工作時間，工資照給（同條第 2 項）。")
    if by_worker:
        r.basis.append("勞動基準法第 15 條第 2 項")
    r.basis.append("勞動基準法第 16 條第 1 項")
    return r


def compute(calc: dict | None, scenario: str | None = None) -> CalcResult | None:
    """From the intent call's "calc" object; None when facts are incomplete.
    *scenario* (clarify scenario) "resignation" means the worker gives notice."""
    if not isinstance(calc, dict) or calc.get("type") not in CALC_TYPES:
        return None
    t = tenure(calc.get("years"), calc.get("months"), calc.get("days"))
    if calc["type"] == "severance":
        return severance_pay(t, calc.get("monthly_wage"), calc.get("pension"))
    if calc["type"] == "annual_leave":
        return annual_leave_days(t)
    return notice_period(t, by_worker=scenario == "resignation")


def missing_facts(calc: dict | None) -> list[str]:
    """Which facts compute() still lacks: 'tenure', 'wage', 'pension'."""
    if not isinstance(calc, dict) or calc.get("type") not in CALC_TYPES:
        return []
    out = []
    if tenure(calc.get("years"), calc.get("months"), calc.get("days")) is None:
        out.append("tenure")
    if calc["type"] == "severance":
        if not calc.get("monthly_wage"):
            out.append("wage")
        if normalize_pension(calc.get("pension")) is None:
            out.append("pension")
    return out
