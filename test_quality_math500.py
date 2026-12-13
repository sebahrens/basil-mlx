import os
from pathlib import Path
import unittest

from quality_data import QualityCase, load_cases
from quality_math500 import grade, normalize, prompt


def make_case(answer):
    return QualityCase("math500", "math500:test", "development", {"problem": "Solve.", "answer": answer}, "test")


class Math500Tests(unittest.TestCase):
    def test_equivalences(self):
        pairs = [
            (r"$\boxed{\frac{4}{8}}$", "0.50"),
            (r"\frac43", "4/3"),
            (r"\frac{2}{\sqrt{3}}", r"\frac{2\sqrt{3}}{3}"),
            (r"\sqrt{72}", "6sqrt(2)"),
            (r"(a+5)(b+2)", "ab+2a+5b+10"),
            ("2x=10", "5=x"),
            (r"\left\{ 2, 1, 2\right\}", "1,2"),
            (r"\{1 \pm \sqrt{5}, -2\}", r"-2, 1+\sqrt{5}, 1-\sqrt{5}"),
            (r"x \in \left[-2,7\right]", "[-2,7]"),
            (r"(3,\infty) \cup (-\infty,2)", r"(-\infty,2) \cup (3,\infty)"),
            (r"1\frac{4}{5}", "1.8"),
            (r"\text{(E)}", "E"),
            (r"90^{\circ}", r"90\text{ degrees}"),
            (r"\$32,\!348", r"\$32348.00"),
        ]
        for reference, answer in pairs:
            with self.subTest(reference=reference, answer=answer):
                result = grade(make_case(reference), answer)
                self.assertEqual(result["status"], "correct", result)
                self.assertTrue(result["correct"])
                self.assertIsNotNone(result["prediction"])
                self.assertEqual(result["prediction"], normalize(reference))

    def test_mismatches_and_contradictions(self):
        for reference, answer in [
            ("(1,2)", "(2,1)"), ("(2,3)", "[2,3)"), ("(1,234)", "1234"),
            ("2", "2,3"), ("2", r"2\pm 1"), ("1/3", ".33333333"),
        ]:
            with self.subTest(reference=reference, answer=answer):
                self.assertEqual(grade(make_case(reference), answer)["status"], "wrong")
        for answer in (r"\boxed{2}\boxed{3}", "2=3", "2=2=3", "", "1+", r"\frac{1}{}", "1/0"):
            with self.subTest(answer=answer):
                self.assertEqual(grade(make_case("2"), answer)["status"], "invalid")
                self.assertIsNone(normalize(answer))

    def test_work_limits_and_unsupported_syntax(self):
        for answer in ("2^999999999", "(a+b+c+d)^16", "("*80 + "2" + ")"*80,
                       "9"*600, r"\int x\,dx", "__import__('os').system('id')"):
            with self.subTest(answer=answer):
                result = grade(make_case("2"), answer)
                self.assertFalse(result["correct"])
                self.assertIsNone(normalize(answer))
        self.assertEqual(grade(make_case("2"), "2^999999999")["status"], "unsupported")
        self.assertEqual(grade(make_case(r"\cot x"), "3")["status"], "wrong")
        for answer in ("cot(x^2)", "cot(x*y)", "cot(cot(x))", "cot(x)^999999999", r"\log(x)"):
            with self.subTest(answer=answer):
                self.assertEqual(grade(make_case(r"\cot x"), answer)["status"], "unsupported")
                self.assertIsNone(normalize(answer))

    def test_cotangent_equivalence_and_singularities(self):
        target = make_case(r"\cot x")
        for answer in ("cot(x)", r"\operatorname{cot}(x)", r"\frac{\cos x}{\sin x}",
                       "1/tan(x)", r"\frac{1}{\tan(x)}"):
            with self.subTest(answer=answer):
                self.assertEqual(grade(target, answer)["status"], "correct")
        self.assertEqual(grade(make_case("1"), r"\cot(\pi/4)")["status"], "correct")
        self.assertEqual(grade(make_case("-cot(2y)"), r"\cot(-2y)")["status"], "correct")
        for answer in ("cot(y)", "tan(x)", "sin(x)", "1/cot(x)", "1"):
            with self.subTest(answer=answer):
                self.assertEqual(grade(target, answer)["status"], "wrong")
        for answer in ("cot(0)", r"\cot(\pi)", "cot", "cot()"):
            with self.subTest(answer=answer):
                self.assertEqual(grade(target, answer)["status"], "invalid")

    @unittest.skipUnless(os.environ.get("BASIL_DATASET_DIR"), "set BASIL_DATASET_DIR for pinned MATH-500")
    def test_pinned_references(self):
        cases = load_cases("math500", Path(os.environ["BASIL_DATASET_DIR"]))
        self.assertEqual(len(cases), 500)
        self.assertIn(cases[0].data["problem"], prompt(cases[0]))
        self.assertNotIn(cases[0].data["solution"], prompt(cases[0]))
        for case in cases:
            with self.subTest(case=case.case_id):
                answer = case.data["answer"]
                result = grade(case, answer)
                self.assertTrue(result["correct"], result)
                self.assertEqual(result["prediction"], normalize(answer))


if __name__ == "__main__":
    unittest.main()
