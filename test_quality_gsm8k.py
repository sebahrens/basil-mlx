import os
from pathlib import Path
import unittest

from quality_data import QualityCase, load_cases
from quality_gsm8k import grade, normalize, prompt
from reasoning_text import extract_answer


class GSM8KTests(unittest.TestCase):
    def test_exact_number_normalization(self):
        for response, expected in (
            ("-1,234.500 dollars", "-2469/2"),
            ("−18", "-18"),
            ("+18.00", "18"),
            ("Final answer: $70,000.", "70000"),
            ("#### 3/6", "1/2"),
            (r"Therefore, $\boxed{\frac{36}{2}}$.", "18"),
            (r"Final answer: \boxed{18\text{ dollars}}", "18"),
            ("The answer is .25 liters.", "1/4"),
            ("18%", "18"),
        ):
            with self.subTest(response=response):
                self.assertEqual(normalize(response), expected)

    def test_rejects_unfinished_and_ambiguous_predictions(self):
        for response in (
            "", "1,23", "4/0", "18 /", "18 plus", "18 dollars and", "18 or 3",
            r"\boxed{18", r"\boxed{18}$", "18.0.0", "18\n3",
            "They sold 9 eggs and earned 18 dollars.",
            "We calculated a subtotal.\n18",
            "Final answer: 18\nFinal answer: 3",
            "Reasoning\n#### 18\nThe answer depends",
            extract_answer("<think>\n#### 18", think=True),
        ):
            with self.subTest(response=response):
                self.assertIsNone(normalize(response))

    def test_grading_uses_only_canonical_suffix(self):
        case = QualityCase("gsm8k", "example", "development",
                           {"question": "What is half a dozen?", "answer": "A dozen is 12.\n#### 6"}, "")
        self.assertEqual(grade(case, "12"), {"correct": False, "status": "wrong", "prediction": "12"})
        self.assertEqual(grade(case, "a dozen"), {"correct": False, "status": "invalid", "prediction": None})
        self.assertIn(case.data["question"], prompt(case))
        self.assertNotIn(case.data["answer"], prompt(case))

    @unittest.skipUnless(os.environ.get("BASIL_QUALITY_DATA_DIR"), "pinned data directory unavailable")
    def test_pinned_gsm8k(self):
        cases = load_cases("gsm8k", Path(os.environ["BASIL_QUALITY_DATA_DIR"]))
        for case in cases:
            canonical = case.data["answer"].rpartition("####")[2]
            self.assertEqual(grade(case, canonical)["status"], "correct", case.case_id)
        # The first three pinned cases have answers 18, 3 and 70000.
        for case, correct, trap in zip(cases, ("36/2 dollars", "Final answer: +3 bolts", "$70,000"),
                                      ("9", "2", "130,000")):
            with self.subTest(case=case.case_id):
                self.assertTrue(grade(case, correct)["correct"])
                self.assertEqual(grade(case, trap)["status"], "wrong")
                self.assertEqual(grade(case, f"Final answer: {correct} and")["status"], "invalid")
