"""Already-answered facts are not asked again.

    python -m unittest tests.test_clarify_scenarios -v
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "Fronted"))
from clarify_scenarios import answered_ids, build_questions  # noqa: E402


class TestAnswered(unittest.TestCase):
    def test_user_case(self):
        ids = answered_ids("我打工了45天，主管不讓我辭職，說要多上30天才能辭職，我該怎麼辦")
        self.assertIn("s1", ids)      # tenure given
        self.assertIn("g3", ids)      # employment type given (打工)
        self.assertNotIn("s2", ids)   # contract term not given

    def test_overtime_facts(self):
        ids = answered_ids("月薪5萬，平日加班3小時")
        self.assertTrue({"o1", "o2", "o3"} <= ids)

    def test_no_false_positive_on_plain_question(self):
        self.assertEqual(answered_ids("公司沒有給加班費是否合法？"), set())
        self.assertEqual(answered_ids("公司可以無故開除我嗎？"), set())
        # a pay date is not tenure
        self.assertNotIn("d3", answered_ids("公司約定每月5日發薪，現在拖了兩個月"))

    def test_chinese_numerals(self):
        self.assertIn("a1", answered_ids("我在這家公司工作兩年了，特休被拒"))

    def test_severance_facts(self):
        text = "我在公司做了 8 年，最近公司業務緊縮要資遣我，我的資遣費要怎麼算？有上限嗎？\n勞退新制，月薪4萬"
        ids = answered_ids(text)
        self.assertTrue({"d3", "d7", "d8"} <= ids)   # tenure, pension plan, wage
        self.assertNotIn("d7", answered_ids("公司要資遣我，資遣費怎麼算？"))
        self.assertEqual([q["id"] for q in build_questions(["d7", "d8"])], ["d7", "d8"])

    def test_sick_leave_facts(self):
        ids = answered_ids("我這幾天重感冒住院請病假，公司說請病假全薪都要扣光，這樣合法嗎？")
        self.assertIn("l2", ids)       # what is deducted: given
        self.assertNotIn("l1", ids)    # days used this year: not given
        self.assertIn("l2", answered_ids("請病假被扣全勤獎金"))
        self.assertNotIn("l2", answered_ids("請病假公司可以不准嗎？"))

    def test_injury_facts(self):
        ids = answered_ids("我早上騎車正常路線上班途中發生車禍骨折，沒辦法工作休養了兩個月，這算職災嗎？薪水怎麼算？")
        self.assertTrue({"i1", "i3", "i5"} <= ids)   # commuting, treated, unable to work
        self.assertNotIn("i6", ids)                  # company compensation: not given
        self.assertEqual(answered_ids("工作受傷，公司需要負責嗎？") & {"i1", "i3", "i5"}, set())


if __name__ == "__main__":
    unittest.main()
