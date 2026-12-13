"""Check the HumanEval grader and public examples with a small fixture."""

import sys
import unittest
from unittest.mock import patch

from quality_data import QualityCase
from quality_humaneval import grade, prompt, public_examples
from quality_sandbox import SandboxResult


STARTER = '''def increment(value: int) -> int:
    """Return one more than value.

    >>> increment(0)
    1
    """
'''
TESTS = '''def check(candidate):
    assert candidate(73) == 74
'''
CASE = QualityCase("humaneval", "fixture", "development", {
    "prompt": STARTER,
    "test": TESTS,
    "entry_point": "increment",
    "canonical_solution": "    return value + 1\n",
}, "")


class HumanEval(unittest.TestCase):
    def test_prompt_and_public_examples_use_only_starter(self):
        rendered = prompt(CASE)
        self.assertIn(STARTER.rstrip(), rendered)
        self.assertNotIn("73", rendered)
        self.assertNotIn("return value + 1", rendered)
        self.assertEqual(public_examples(STARTER), (("increment(0)\n", "1\n"),))

    def test_malformed_public_examples_provide_no_evidence(self):
        starter = "def increment(value):\n    \"\"\"Example.\n\n      >>> increment(0)\n    1\n    \"\"\"\n"
        self.assertEqual(public_examples(starter), ())

    def test_invalid_syntax_or_signature(self):
        for answer in ("    return (", "def increment(other):\n    return other + 1", "    # no solution"):
            with self.subTest(answer=answer), patch("quality_humaneval.run_python") as sandbox:
                result = grade(CASE, answer)
                self.assertEqual(result, {"correct": False, "status": "invalid", "prediction": None})
                sandbox.assert_not_called()

    def test_records_evaluated_source_and_harness(self):
        completion = "def increment(value: int) -> int:\n    return value + 1"
        with patch("quality_humaneval.run_python", return_value=SandboxResult("passed")) as sandbox:
            result = grade(CASE, completion)
        self.assertTrue(result["correct"])
        self.assertEqual(result["prediction"], STARTER + CASE.data["canonical_solution"])
        sandbox.assert_called_once_with(f'{result["prediction"]}\n{TESTS}\ncheck(increment)\n', timeout_s=3.0)

    def test_infrastructure_failure_remains_distinct(self):
        with patch("quality_humaneval.run_python", return_value=SandboxResult("infrastructure_error")):
            result = grade(CASE, "return value + 1")
        self.assertFalse(result["correct"])
        self.assertEqual(result["status"], "infrastructure_error")

    @unittest.skipUnless(sys.platform == "darwin", "macOS sandbox required")
    def test_passing_wrong_syntax_and_timeout_fixtures(self):
        cases = (
            ("```python\n    return value + 1\n```", "correct", "passed"),
            ("    return 0", "wrong", "test_failure"),
            ("    return (", "invalid", None),
            ("    while True:\n        pass", "wrong", "timeout"),
        )
        for source, status, sandbox_status in cases:
            with self.subTest(status=status, sandbox_status=sandbox_status):
                result = grade(CASE, source, timeout_s=0.75)
                self.assertEqual(result["status"], status, result)
                self.assertEqual(result["correct"], status == "correct", result)
                self.assertEqual(result.get("sandbox_status"), sandbox_status, result)
