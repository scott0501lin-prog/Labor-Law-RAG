"""labor_calc vs. 勞動部 examples and table.

    python -m unittest tests.test_labor_calc -v

- 資遣費: 勞動部 example, 平均工資 30,000, 年資 3 年 6 個月 15 日 →
  新制 53,125 元, 舊制 107,500 元.
- 特別休假: 勞動部 「附圖-特別休假日數」 (6 個月 3 日 … 滿 24 年 30 日).
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "Fronted"))
from labor_calc import (annual_leave_days, compute, missing_facts,  # noqa: E402
                        notice_period, severance_pay, tenure)

MOL_LEAVE_TABLE = {(0, 6): 3, (1, 0): 7, (2, 0): 10, (3, 0): 14, (4, 0): 14, (5, 0): 15,
                   (9, 0): 15, (10, 0): 16, (11, 0): 17, (12, 0): 18, (13, 0): 19, (14, 0): 20,
                   (15, 0): 21, (20, 0): 26, (23, 0): 29, (24, 0): 30, (25, 0): 30, (40, 0): 30}


class TestSeverance(unittest.TestCase):
    def test_mol_example_new(self):
        r = severance_pay(tenure(3, 6, 15), 30000, "新制")
        self.assertIn("53,125 元", r.result)
        self.assertIn("勞工退休金條例第 12 條第 1 項", r.basis)

    def test_mol_example_old(self):
        r = severance_pay(tenure(3, 6, 15), 30000, "舊制")
        self.assertIn("107,500 元", r.result)
        self.assertIn("勞動基準法第 17 條第 1 項", r.basis)

    def test_new_capped_at_six_months(self):
        self.assertIn("240,000 元", severance_pay(tenure(20, 0, 0), 40000, "新制").result)

    def test_old_no_cap(self):
        self.assertIn("800,000 元", severance_pay(tenure(20, 0, 0), 40000, "舊制").result)

    def test_needs_pension_and_wage(self):
        self.assertIsNone(severance_pay(tenure(3, 0, 0), 30000, None))
        self.assertIsNone(severance_pay(tenure(3, 0, 0), 30000, "不確定"))
        self.assertIsNone(severance_pay(tenure(3, 0, 0), None, "新制"))
        self.assertIsNone(severance_pay(None, 30000, "新制"))


class TestAnnualLeave(unittest.TestCase):
    def test_mol_table(self):
        for (y, m), days in MOL_LEAVE_TABLE.items():
            with self.subTest(years=y, months=m):
                self.assertIn(f" {days} 日", annual_leave_days(tenure(y, m, 0)).result)

    def test_arithmetic_line_over_ten_years(self):
        # the model once explained 12 年 as 「10 日 + 1 + 1 = 18 日」; the block gives the sum
        self.assertIn("滿 12 年為 16 + (12 − 10) = 18 日", annual_leave_days(tenure(12, 0, 0)).as_prompt())

    def test_between_tiers_and_under_six_months(self):
        self.assertIn(" 7 日", annual_leave_days(tenure(1, 11, 29)).result)
        self.assertIn("尚無特別休假", annual_leave_days(tenure(0, 5, 29)).result)
        self.assertIn(" 3 日", annual_leave_days(tenure(0, 0, 200)).result)   # 6 個月 20 日


class TestNotice(unittest.TestCase):
    def test_tiers(self):
        for ymd, days in [((0, 3, 0), 10), ((0, 11, 29), 10), ((1, 0, 0), 20),
                          ((2, 11, 0), 20), ((3, 0, 0), 30), ((15, 0, 0), 30)]:
            with self.subTest(tenure=ymd):
                self.assertIn(f"{days} 日前預告", notice_period(tenure(*ymd)).result)

    def test_worker_resigning(self):
        r = notice_period(tenure(2, 0, 0), by_worker=True)
        self.assertIn("勞工應於 20 日前預告雇主", r.result)
        self.assertIn("勞動基準法第 15 條第 2 項", r.basis)
        self.assertNotIn("謀職", r.as_prompt())     # §16 II/III are the employer's side
        self.assertIn("謀職", notice_period(tenure(2, 0, 0)).as_prompt())
        self.assertIn("勞工應於", compute({"type": "notice", "years": 2}, "resignation").result)

    def test_under_three_months_not_stated(self):
        self.assertIn("未規定", notice_period(tenure(0, 2, 29)).result)


class TestHelpers(unittest.TestCase):
    def test_tenure(self):
        self.assertEqual(tenure(0, 18, 0), (1, 6, 0))
        self.assertEqual(tenure(None, None, 45), (0, 1, 15))
        self.assertIsNone(tenure(None, None, None))
        self.assertIsNone(tenure(1.5, 0, 0))   # the model must split 1.5 years into years + months

    def test_compute_and_missing_facts(self):
        calc = {"type": "severance", "years": 3, "months": 6, "days": 15,
                "monthly_wage": 30000, "pension": "新制"}
        self.assertIn("53,125", compute(calc).as_prompt())
        self.assertEqual(missing_facts(calc), [])
        self.assertEqual(missing_facts({"type": "severance", "years": 2}), ["wage", "pension"])
        self.assertEqual(missing_facts({"type": "annual_leave"}), ["tenure"])
        self.assertIsNone(compute({"type": "other"}))
        self.assertEqual(missing_facts(None), [])


if __name__ == "__main__":
    unittest.main()
