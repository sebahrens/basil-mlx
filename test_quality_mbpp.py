"""Tests for sanitized MBPP task formatting and isolated pass@1."""

import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

from quality_data import QualityCase, load_cases
from quality_mbpp import grade, prompt
from quality_sandbox import SandboxResult


def fixture(**changes):
    data = {
        "prompt": "Return the integer square root. For example, the square root of 9 is 3.",
        "code": "def root(n):\n    return math.isqrt(n)",
        "test_imports": ["import math"],
        "test_list": ["assert root(100) == 10", "assert root(64) == 8"],
    }
    return QualityCase("mbpp", "mbpp:example", "development", {**data, **changes}, "")


class MBPPFormattingTests(unittest.TestCase):
    def test_prompt_exposes_api_and_public_example_only(self):
        case = fixture(code="def root(n):\n    return helper(n)\ndef helper(n):\n    return math.isqrt(n)")
        formatted = prompt(case)
        self.assertIn(case.data["prompt"], formatted)
        self.assertIn("`" + "root" + "`", formatted)
        self.assertNotIn("helper", formatted)
        for secret in (case.data["code"], *case.data["test_imports"], *case.data["test_list"]):
            self.assertNotIn(secret, formatted)
        visible = fixture()
        del visible.data["test_imports"], visible.data["test_list"]
        self.assertIn(visible.data["prompt"], prompt(visible))

    def test_reports_unsupported_rows_and_unavailable_sandbox(self):
        code = "def root(n): return n"
        self.assertEqual(grade(fixture(test_list=[]), code)["status"], "unsupported")
        with patch("quality_mbpp.run_python", return_value=SandboxResult("infrastructure_error")):
            self.assertEqual(grade(fixture(), code)["status"], "infrastructure_error")

    def test_rejects_missing_and_ambiguous_fences(self):
        fence = "`" * 3
        for completion in ("", f"{fence}python\ndef root(n): return n",
                           f"{fence}python\npass\n{fence}\n{fence}python\npass\n{fence}"):
            with self.subTest(completion=completion), patch("quality_mbpp.run_python") as runner:
                self.assertEqual(grade(fixture(), completion),
                                 {"correct": False, "status": "invalid", "prediction": None})
                runner.assert_not_called()


@unittest.skipUnless(sys.platform == "darwin", "requires macOS Seatbelt")
class MBPPExecutionTests(unittest.TestCase):
    def test_setup_imports_and_fenced_answer(self):
        code = "def root(n):\n    return math.isqrt(n)"
        fence = "`" * 3
        result = grade(fixture(), f"An implementation:\n{fence}python\n{code}\n{fence}\n")
        self.assertEqual(result, {"correct": True, "status": "correct", "prediction": code})

    def test_wrong_assertion_missing_function_and_syntax_error(self):
        self.assertEqual(grade(fixture(), "def root(n): return 10")["status"], "wrong")
        self.assertEqual(grade(fixture(), "def other(n): return n")["status"], "wrong")
        self.assertEqual(grade(fixture(), "def root(:")["status"], "invalid")

    def test_timeout_scores_as_wrong(self):
        result = grade(fixture(), "while True: pass", timeout_s=0.5)
        self.assertEqual(result, {"correct": False, "status": "wrong", "prediction": "while True: pass"})

    @unittest.skipUnless(os.environ.get("BASIL_QUALITY_DATA_DIR"), "pinned data directory unavailable")
    def test_pinned_canonical_samples(self):
        cases = load_cases("mbpp", Path(os.environ["BASIL_QUALITY_DATA_DIR"]))
        # One ordinary case, one with setup imports, and one with a trailing
        # helper definition. These exercise formatting and the actual runner.
        samples = [cases[0], next(case for case in cases if case.data["test_imports"]),
                   next(case for case in cases if case.case_id == "mbpp:223")]
        for case in samples:
            with self.subTest(case=case.case_id):
                self.assertTrue(grade(case, case.data["code"])["correct"])
                formatted = prompt(case)
                for assertion in case.data["test_list"]:
                    self.assertNotIn(assertion, formatted)
