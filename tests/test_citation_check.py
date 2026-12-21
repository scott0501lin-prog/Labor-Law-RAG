"""Citation check on hand-written answers (no database or API calls).

    python -m unittest tests.test_citation_check -v
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "Fronted"))
from citation_check import check_answer, find_citations, paragraph_count  # noqa: E402

ART79 = """【勞動基準法 第 79 條】
有下列各款規定行為之一者，處新臺幣二萬元以上一百萬元以下罰鍰：
一、違反第二十一條第一項、第二十二條至第二十五條規定。
二、違反主管機關依第二十七條限期給付工資之命令。
違反第三十條第五項或第四十九條第五項規定者，處新臺幣九萬元以上四十五萬元以下罰鍰。
違反第七條、第七十條規定者，處新臺幣二萬元以上三十萬元以下罰鍰。
有前三項規定行為之一者，主管機關得加重其罰鍰至法定罰鍰最高額二分之一。"""
ART24 = """【勞動基準法 第 24 條】
雇主延長勞工工作時間者，其延長工作時間之工資，依下列標準加給：
一、延長工作時間在二小時以內者，按平日每小時工資額加給三分之一以上。
二、再延長工作時間在二小時以內者，按平日每小時工資額加給三分之二以上。"""
ART30 = "【勞動基準法 第 30 條】\n雇主應置備勞工出勤紀錄，並保存五年。"
DB = {("勞動基準法", "第 79 條"): ART79, ("勞動基準法", "第 24 條"): ART24,
      ("勞動基準法", "第 30 條"): ART30,
      ("勞動基準法施行細則", "第 7 條"): "【勞動基準法施行細則 第 7 條】\n勞動契約應約定工作場所。"}


class TestCitationCheck(unittest.TestCase):
    def test_paragraph_count_skips_items(self):
        self.assertEqual(paragraph_count(ART79), 4)

    def test_correct_answer_passes(self):
        ans = ("### 結論與做法\n依勞基法第 24 條計算。\n### 法條依據\n"
               "- 勞動基準法第 24 條：延長 2 小時以內加給 1/3 以上（4/3 倍，約 1.33 倍）。\n"
               "- 勞動基準法第 79 條第 2 項：違反出勤紀錄規定，處 9 萬元以上 45 萬元以下罰鍰。\n"
               "- 勞動基準法施行細則第 7 條：勞動契約應約定工作場所。")
        r = check_answer(ans, DB)
        self.assertEqual(r.problems, [])
        self.assertEqual(r.checked, 3)

    def test_nonexistent_article(self):
        r = check_answer("### 法條依據\n- 勞動基準法第 99 條：不存在的規定。", DB)
        self.assertTrue(any("第99條" in p and "找不到" in p for p in r.problems))

    def test_nonexistent_paragraph(self):
        r = check_answer("依勞動基準法第 79 條第 6 項處罰。", DB)
        self.assertTrue(any("第6項" in p for p in r.problems))

    def test_wrong_amount(self):
        r = check_answer("### 法條依據\n- 勞動基準法第 79 條第 2 項：處 10 萬元以上 50 萬元以下罰鍰。", DB)
        self.assertTrue(any("100000" in p and "500000" in p for p in r.problems))

    def test_law_resolution(self):
        cites = find_citations("依勞動基準法施行細則第 7 條，以及同法第 99 條、勞基法第 32-1 條、第三十條之一。")
        self.assertEqual([(c.law, c.article_no) for c in cites],
                         [("勞動基準法施行細則", "第 7 條"), ("勞動基準法施行細則", "第 99 條"),
                          ("勞動基準法", "第 32-1 條"), ("勞動基準法", "第 30-1 條")])

    def test_numbers_outside_basis_not_checked(self):
        # 試算 numbers in the body are the calculator's, not quotes of the article
        r = check_answer("### 結論與做法\n依勞動基準法第 24 條，約 903 元。", DB)
        self.assertEqual(r.problems, [])


class TestFalseAlarmFixes(unittest.TestCase):
    def test_numbers_checked_against_all_articles_on_line(self):
        ans = "### 法條依據\n- 勞動基準法第 24 條、第 79 條：未依規定加給者，處 2 萬元以上 100 萬元以下罰鍰。"
        self.assertEqual(check_answer(ans, DB).problems, [])

    def test_bare_article_falls_back_to_law_that_has_it(self):
        db = dict(DB)
        db[("勞動基準法", "第 70 條")] = "【勞動基準法 第 70 條】\n雇主僱用勞工人數在三十人以上者，應訂立工作規則。"
        ans = "依勞動基準法施行細則第 7 條與第 70 條，僱用 30 人以上應訂立工作規則。"
        r = check_answer(ans, db)
        self.assertEqual(r.problems, [])
        self.assertIn(("勞動基準法", "第 70 條"), {(c.law, c.article_no) for c in r.citations})

    def test_explicit_law_is_not_reassigned(self):
        r = check_answer("勞動基準法施行細則第 70 條規定如下。", DB)
        self.assertTrue(any("施行細則第70條" in p for p in r.problems))


class TestYearsAndWording(unittest.TestCase):
    def test_western_year_matches_minguo_year_in_text(self):
        db = dict(DB)
        db[("勞工退休金條例", "第 8 條")] = "【勞工退休金條例 第 8 條】\n本條例自中華民國九十四年七月一日施行。"
        r = check_answer("### 法條依據\n- 勞工退休金條例第 8 條：2005 年 7 月 1 日起施行。", db)
        self.assertEqual(r.problems, [])

    def test_year_not_in_cited_article_is_reported_softly(self):
        r = check_answer("### 法條依據\n- 勞動基準法第 30 條：2005 年起雇主應置備出勤紀錄。", DB)
        self.assertEqual(len(r.problems), 1)
        self.assertIn("找不到", r.problems[0])
        self.assertNotIn("不符", r.problems[0])


class TestOutsideLaws(unittest.TestCase):
    ACC = "勞工職業災害保險及保護法"

    def setUp(self):
        self.db = dict(DB)
        # 勞基法 has the same article number, which used to hide the mistake
        self.db[("勞動基準法", "第 42 條")] = "【勞動基準法 第 42 條】\n不得強制其工作。"
        self.db[(self.ACC, "第 42 條")] = f"【{self.ACC} 第 42 條】\n得請領傷病給付。"
        self.db[(self.ACC, "第 90 條")] = f"【{self.ACC} 第 90 條】\n得請求其返還。"

    def test_laobao_law_is_reported(self):
        for cite in ("勞保法第 42 條", "勞保法第 90 條", "「勞保法」第 42 條"):
            r = check_answer(f"傷病給付最長 2 年（{cite}）。", self.db)
            self.assertEqual(len(r.problems), 1, cite)
            self.assertIn("災保法", r.problems[0])

    def test_correct_short_name_passes(self):
        r = check_answer("傷病給付（災保法第 42 條）、返還（災保法第 90 條）。", self.db)
        self.assertEqual(r.problems, [])
        self.assertEqual({c.law for c in r.citations}, {self.ACC})

    def test_bare_article_on_same_line_inherits_outside_law(self):
        r = check_answer("依勞工保險條例第 28 條、第 42 條辦理。", self.db)
        self.assertEqual(len(r.problems), 2)

    def test_outside_law_does_not_leak_to_next_line(self):
        r = check_answer("依勞工保險條例第 28 條辦理。\n另依第 24 條計算。", self.db)
        self.assertEqual(len(r.problems), 1)
        self.assertEqual(r.citations[-1].law, "勞動基準法")

    def test_outside_enforcement_rules_are_not_lsa_rules(self):
        r = check_answer("依勞工保險條例施行細則第 7 條辦理。", self.db)
        self.assertEqual(len(r.problems), 1)

    def test_cheng_is_read_as_percent(self):
        db = {(self.ACC, "第 42 條"): f"【{self.ACC} 第 42 條】\n第三個月起按百分之七十發給。"}
        for words, n in (("七成", 0), ("7 成", 0), ("七成發給", 0), ("八成", 1), ("七成五", 1)):
            r = check_answer(f"### 法條依據\n- {self.ACC}第 42 條：第三個月起按{words}。", db)
            self.assertEqual(len(r.problems), n, words)

    def test_paragraph_reference_is_not_an_amount(self):
        r = check_answer("### 法條依據\n- 勞動基準法第 24 條：加班費標準（該條第 3 項另有規定）。", DB)
        self.assertEqual(r.problems, [])


if __name__ == "__main__":
    unittest.main()
