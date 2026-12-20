"""scope_guard.keep_in_scope

    python -m unittest tests.test_scope_guard -v
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "Fronted"))
from scope_guard import keep_in_scope  # noqa: E402


class TestScopeGuard(unittest.TestCase):
    def test_labor_questions_kept(self):
        # 台北 FAQ questions a model call referred on some runs
        for q in ["勞工是否可請安胎假？",
                  "選舉罷免投票日給假及給付工資原則",
                  "事業單位內全體本國籍勞工若均選擇新制，並結清其適用新制前保留之工作年資後，"
                  "如僱用外籍移工，能否依據勞工退休準備金提撥及管理辦法第9條規定領回勞工退休準備賸餘款？",
                  "勞工請普通傷病假，雇主可以扣全勤獎金嗎？",
                  "部分工時勞工懷孕生產，可以請產假嗎？",
                  "何謂結清年資？"]:   # 勞退條例 §11; the answer call referred it in the 12-20 timing run
            with self.subTest(q=q):
                self.assertTrue(keep_in_scope(q))

    def test_out_of_scope_subjects_left_to_model(self):
        # regression_cases.json out_of_scope / mixed questions, and a non-labor one
        for q in ["生理假請求時，雇主可以視為缺勤而影響全勤獎金嗎？",
                  "受僱者同時撫育子女2人以上，可以申請未滿30日的育嬰留職停薪嗎？",
                  "夜班工作時間跨兩個曆日的受僱者，請陪產假或生理假時要怎麼計算給假？",
                  "員工在職場遭到主管性騷擾，公司要負什麼責任？",
                  "建教生沒有被事業單位申報參加勞工保險，雇主會被處罰嗎？",
                  "受僱者育嬰留職停薪期滿後申請復職，雇主可以把他調到別的職務嗎？",
                  "我想問股票股利要怎麼報稅？",
                  "估算足額提撥後補存至專戶的差額是否可列為費用扣稅?"]:   # a tax question
            with self.subTest(q=q):
                self.assertFalse(keep_in_scope(q))


if __name__ == "__main__":
    unittest.main()
