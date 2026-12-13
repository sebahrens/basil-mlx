import unittest

from quality_vote import vote


def candidate(answer, finish="stop", seed=42):
    return {"answer": answer, "finish_reason": finish, "seed": seed}


class QualityVoteTests(unittest.TestCase):
    def test_math_equivalence_selects_first_matching_original(self):
        original = r"\boxed{\sqrt{8}/4}"
        candidates = [
            candidate(original),
            candidate(r"\frac{\sqrt{2}}{2}", seed=43),
            candidate("0", seed=44),
            candidate(original, "length", seed=45),
        ]
        result = vote("math500", candidates)
        self.assertEqual(result["status"], "selected")
        self.assertEqual(result["selected_index"], 0)
        self.assertEqual(result["answer"], original)
        self.assertEqual(result["count"], 4)
        self.assertEqual(result["eligible_count"], 3)
        self.assertEqual(result["agreement"], 2 / 3)
        self.assertEqual([group["indices"] for group in result["groups"]], [[0, 1], [2]])

    def test_tie_is_explicit_and_does_not_read_labels(self):
        candidates = [candidate("Final answer: 0.5"), candidate("5"), candidate("1/2"), candidate("5")]
        expected = vote("gsm8k", candidates)
        self.assertEqual(expected["status"], "tie")
        self.assertIsNone(expected["selected_index"])
        self.assertIsNone(expected["answer"])
        self.assertEqual(expected["agreement"], 0.5)
        self.assertEqual([group["count"] for group in expected["groups"]], [2, 2])
        for index, row in enumerate(candidates):
            row.update(correct=index == 1, expected="5", reference="5")
        self.assertEqual(vote("gsm8k", candidates), expected)

    def test_abstention_for_all_invalid_or_capped(self):
        for candidates in ([], [candidate("2", "context_length")],
                           [candidate("2 is my guess"), candidate("2", "length")]):
            with self.subTest(candidates=candidates):
                result = vote("gsm8k", candidates)
                self.assertEqual(result["status"], "abstain")
                self.assertIsNone(result["selected_index"])
                self.assertIsNone(result["answer"])
                self.assertEqual(result["groups"], [])
                self.assertEqual(result["eligible_count"], 0)
                self.assertEqual(result["agreement"], 0.0)

    def test_completed_singleton_preserves_answer_even_without_a_key(self):
        original = "  unsupported math prose"
        result = vote("gsm8k", [candidate(original)])
        self.assertEqual(result["status"], "selected")
        self.assertEqual(result["selected_index"], 0)
        self.assertEqual(result["answer"], original)
        self.assertEqual(result["eligible_count"], 0)
        self.assertEqual(result["groups"], [])

    def test_code_uses_syntax_and_keeps_indented_original(self):
        original = "    return 'ok'  # comment\n"
        fenced = '```python\nreturn "ok"\n```'
        result = vote("humaneval", [candidate(original), candidate(fenced), candidate("return:")])
        self.assertEqual(result["selected_index"], 0)
        self.assertEqual(result["answer"], original)
        self.assertEqual(result["agreement"], 1.0)
        self.assertEqual(result["eligible_count"], 2)
        self.assertEqual([group["indices"] for group in result["groups"]], [[0, 1]])

    def test_code_keeps_different_function_bodies_distinct(self):
        candidates = [candidate("def f(): return 1"), candidate("def f(): return 2")]
        self.assertEqual(vote("mbpp", candidates)["status"], "tie")


if __name__ == "__main__":
    unittest.main()
