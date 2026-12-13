"""Verify public-check outcomes and keep held-out data out of the runner."""

from functools import partial
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from quality_data import QualityCase
from quality_humaneval import prompt as human_prompt
from quality_public import verify
from quality_sandbox import SandboxResult, run_python


STARTER = '''def increment(value):
    """Add one.

    >>> increment(3)
    4
    """
'''
PASS = "    return value + 1"


def case(held_out):
    return QualityCase("humaneval", "fixture", "development", {
        "prompt": STARTER,
        "test": held_out,
        "canonical_solution": "held-out canonical solution",
        "entry_point": "increment",
    }, "")


class PublicVerifier(unittest.TestCase):
    def test_held_out_values_do_not_affect_the_sandbox_input(self):
        first = human_prompt(case("held-out assertion A"))
        second = human_prompt(case("held-out assertion B"))
        self.assertEqual(first, second)
        with patch("quality_public.run_python", return_value=SandboxResult("passed")) as sandbox:
            self.assertEqual(verify("humaneval", first, PASS), verify("humaneval", second, PASS))
        scripts = [call.args[0] for call in sandbox.call_args_list]
        self.assertEqual(len(scripts), 2)
        self.assertEqual(scripts[0], scripts[1])
        self.assertIn("increment(3)", scripts[0])
        self.assertNotIn("held-out", scripts[0])
        with self.assertRaises(TypeError):
            verify("humaneval", case("held-out assertion C"), PASS)

    def test_missing_or_ambiguous_examples_are_insufficient(self):
        prompts = (
            ("humaneval", "Complete the function."),
            ("mbpp", "Return one more than the argument.\n\nDefine `increment`. Return only Python code."),
            ("mbpp", "Example:\nassert True\n\nDefine `increment`. Return only Python code."),
            ("gsm8k", "What is 2 + 2?"),
        )
        with patch("quality_public.run_python") as sandbox:
            for suite, text in prompts:
                with self.subTest(suite=suite, text=text):
                    result = verify(suite, text, PASS)
                    self.assertEqual(result["status"], "insufficient_evidence")
                    self.assertEqual(result["evidence"]["checks"], 0)
            sandbox.assert_not_called()

    def test_timeout_and_infrastructure_outcomes_are_distinct(self):
        text = human_prompt(case("held-out assertion"))
        with patch("quality_public.run_python", side_effect=[
            SandboxResult("timeout"), SandboxResult("infrastructure_error"),
        ]):
            self.assertEqual(verify("humaneval", text, PASS)["status"], "timeout")
            self.assertEqual(verify("humaneval", text, PASS)["status"], "infrastructure_error")

    @unittest.skipUnless(sys.platform == "darwin", "macOS sandbox required")
    def test_public_humaneval_and_mbpp_assertions(self):
        text = human_prompt(case("held-out assertion"))
        self.assertEqual(verify("humaneval", text, PASS)["status"], "passed")
        self.assertEqual(verify("humaneval", text, "    return 0")["status"], "failed")
        mbpp = (
            "Return one more than the argument.\nExample:\nassert increment(3) == 4\n\n"
            "Define `increment`. Return only Python code."
        )
        self.assertEqual(verify("mbpp", mbpp, f"def increment(value):\n{PASS}")["status"], "passed")
        self.assertEqual(verify("mbpp", mbpp, "def increment(value):\n    return 0")["status"], "failed")

    @unittest.skipUnless(sys.platform == "darwin", "macOS sandbox required")
    def test_compares_literal_values_and_reports_real_timeout(self):
        text = human_prompt(case("held-out assertion")).replace("    4\n", '    "4"\n')
        self.assertEqual(verify("humaneval", text, "    return '4'")["status"], "passed")
        self.assertEqual(verify("humaneval", text, "    return 4")["status"], "failed")
        with patch("quality_public.run_python", partial(run_python, timeout_s=0.75)):
            result = verify("humaneval", text, "    while True:\n        pass")
        self.assertEqual(result["status"], "timeout")
        self.assertEqual(result["evidence"]["sandbox_status"], "timeout")

    @unittest.skipUnless(sys.platform == "darwin", "macOS sandbox required")
    def test_candidate_cannot_read_held_out_file_even_with_its_path(self):
        text = human_prompt(case("held-out assertion"))
        with TemporaryDirectory() as directory:
            held_out = Path(directory) / "holdout.txt"
            held_out.write_text("10", encoding="utf-8")
            source = (
                f"    try:\n        with open({str(held_out)!r}) as held_out:\n"
                "            return int(held_out.read())\n"
                "    except PermissionError:\n        return value + 1"
            )
            self.assertEqual(verify("humaneval", text, source)["status"], "passed")
