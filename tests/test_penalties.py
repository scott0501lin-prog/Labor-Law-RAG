"""Which paragraph of a penalty article applies (real statute text).

    python -m unittest tests.test_penalties -v
"""
import json
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "Fronted"))
from penalties import applicable_paragraphs  # noqa: E402

with open(os.path.join(ROOT, "backend", "scraper2", "data", "labor_standards_act.json"), encoding="utf-8") as f:
    ART79 = next(a["text"] for a in json.load(f) if a["article_no"] == "第 79 條")


class TestApplicableParagraphs(unittest.TestCase):
    def test_single_paragraph(self):
        self.assertEqual(applicable_paragraphs(ART79, ["第 43 條"]), "違反第 43 條 → 第 1 項")
        self.assertEqual(applicable_paragraphs(ART79, ["第 16 條"]), "違反第 16 條 → 第 3 項")
        self.assertEqual(applicable_paragraphs(ART79, ["第 24 條"]), "違反第 24 條 → 第 1 項")   # range

    def test_article_in_two_paragraphs(self):
        self.assertIn("第 1 項或第 2 項", applicable_paragraphs(ART79, ["第 30 條"]))

    def test_uncited_article(self):
        self.assertEqual(applicable_paragraphs(ART79, ["第 2 條"]), "")


if __name__ == "__main__":
    unittest.main()
