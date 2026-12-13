import json
from pathlib import Path
import unittest

from benchmark_quality import extract_answer, replay_legacy, score_answer


class FinalAnswerTests(unittest.TestCase):
    def test_completed_answers(self):
        for answer in (
            "Reasoning.\n\n\\boxed{72}",
            "Reasoning.\n\\[ \\boxed{72} \\]",
            "So, the answer is $\\boxed{72}$.",
            "72",
            "Final answer: 72.",
            "```python\n72\n```",
        ):
            with self.subTest(answer=answer):
                self.assertEqual(
                    score_answer(answer, "72", "stop"),
                    {"final_answer": "72", "correct": True},
                )

    def test_malformed_answers(self):
        for answer in (
            r"\boxed{72",
            r"\[\boxed{72}",
            "\\[\n72",
            "\\[\n\\boxed{72}",
            r"\boxed{72}\]",
            r"72 \text",
            "11 + 61 = 72",
            "```python\n72",
            "```python\n72\n```\nMore text follows.",
            r"\boxed{72} and",
        ):
            with self.subTest(answer=answer):
                self.assertEqual(
                    score_answer(answer, "72", "stop"),
                    {"final_answer": None, "correct": False},
                )

    def test_capped_answers_are_unscored(self):
        for answer in (r"\boxed{72}", r"= 72 \text"):
            with self.subTest(answer=answer):
                for reason in ("length", "context_length"):
                    self.assertEqual(
                        score_answer(answer, "72", reason),
                        {"final_answer": None, "correct": None},
                    )

    def test_native_thought_is_removed_before_scoring(self):
        text = "\n<think>\n72\n```\n</think>\n\n\\boxed{36}\n"
        self.assertEqual(extract_answer(text, think=True), r"\boxed{36}")
        self.assertEqual(score_answer(text, "72", "stop", think=True),
                         {"final_answer": "36", "correct": False})
        self.assertEqual(score_answer(text, "36", "length", think=True),
                         {"final_answer": None, "correct": None})

    def test_extract_answer_preserves_code_indentation(self):
        code = "    result = 72\n    return result"
        self.assertEqual(extract_answer(code), code)
        self.assertEqual(extract_answer("<think>Calculate.\n</think>\n\n" + code, think=True), code)

    def test_invalid_thought_boundaries_do_not_fall_back_to_numbers(self):
        for text in (
            "<think>\n72",
            "<think>\n72\n</thin",
            "<think>\n72\n</think",
            "<think>\n72\n</think>",
            "</think>\n72",
            "intermediate prose <think>72</think>\n72",
            "<Think>36</think>\n72",
            "<think >36</think>\n72",
            "<think><think>36</think>\n72",
            "<think>36</think><think>36</think>\n72",
        ):
            with self.subTest(text=text):
                self.assertEqual(extract_answer(text), "")
                self.assertEqual(score_answer(text, "72", "stop"),
                                 {"final_answer": None, "correct": False})

    def test_native_thinking_requires_both_markers(self):
        self.assertEqual(extract_answer("72", think=True), "")
        self.assertEqual(score_answer("72", "72", "stop", think=True),
                         {"final_answer": None, "correct": False})
        self.assertEqual(extract_answer("72"), "72")

    def test_legacy_replay(self):
        with Path(__file__).with_name("benchmarks").joinpath("benchmark_mac.jsonl").open() as source:
            rows = [replay_legacy(json.loads(line)) for line in source]
        for backend in ("mps", "mlx"):
            scores = [row["correct"] for row in rows if row["backend"] == backend]
            self.assertEqual((scores.count(True), scores.count(False), scores.count(None)), (8, 2, 2))


if __name__ == "__main__":
    unittest.main()
