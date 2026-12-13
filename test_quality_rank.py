import json
import unittest
from unittest.mock import patch

from quality_rank import rank


def candidate(answer, *, text=None, finish_reason="stop", seed=0):
    return dict(answer=answer, text=text, finish_reason=finish_reason, seed=seed,
                tokens=12, seconds=0.5, peak_bytes=20 + seed)


class QualityRankTests(unittest.TestCase):
    def test_verified_arithmetic_beats_votes_and_vetoes_contradiction(self):
        rows = [
            candidate("4", text="2+2=5"),
            candidate("4"),
            candidate("4"),
            candidate("5", text="2+3=5", seed=3),
            candidate("5", text="2+3=5", finish_reason="length"),
        ]
        originals = [row.copy() for row in rows]
        result = rank("gsm8k", "A public question", rows)
        self.assertEqual(rows, originals)
        self.assertEqual((result["status"], result["selected_index"]), ("selected", 3))
        self.assertEqual(result["groups"][0]["indices"], [3])
        self.assertEqual(result["reason"], "verified_vote")
        self.assertEqual(result["cost"]["tokens"], 60)
        self.assertEqual(result["cost"]["peak_bytes"], 23)
        self.assertEqual(result["candidates"][3]["provenance"]["seed"], 3)
        checks = [entry["verification"] for entry in result["candidates"]]
        self.assertEqual([check["status"] for check in checks],
                         ["contradiction", "unverifiable", "unverifiable", "verified", "not_checked"])
        self.assertEqual(result["verification_seconds"], sum(check["seconds"] for check in checks))
        self.assertGreater(result["verification_seconds"], 0)
        json.dumps(result, allow_nan=False)

    def test_unrelated_equality_cannot_overrule_consensus(self):
        for suite, answer in (("gsm8k", "Final answer: 42"), ("math500", r"\boxed{42}")):
            with self.subTest(suite=suite):
                rows = [candidate(answer, text=f"1 + 1 = 2\n{answer}"), candidate("2"), candidate("2")]
                result = rank(suite, "What is 1 + 1?", rows)
                self.assertEqual((result["selected_index"], result["reason"]), (1, "fallback_vote"))
                evidence = result["candidates"][0]["verification"]
                self.assertEqual(evidence["status"], "unverifiable")
                self.assertEqual(evidence["reason"], "final_equality_mismatch")
                self.assertEqual(evidence["answer_binding"],
                                 {"normalized_answer": "42", "final_equality_value": "2"})
                self.assertEqual(evidence["evidence"][0]["status"], "verified")

    def test_equivalent_fraction_is_bound_to_last_equality(self):
        for suite, answer in (("gsm8k", "Final answer: 0.5"), ("math500", r"\boxed{\frac{2}{4}}")):
            with self.subTest(suite=suite):
                distractors = [candidate("2"), candidate("2")]
                rows = [candidate(answer, text="1 + 1 = 2\n1 / 4 + 1 / 4 = 1 / 2"), *distractors]
                result = rank(suite, "Public prompt", rows)
                self.assertEqual((result["selected_index"], result["reason"]), (0, "verified_vote"))
                evidence = result["candidates"][0]["verification"]
                self.assertEqual(evidence["answer_binding"],
                                 {"normalized_answer": "1/2", "final_equality_value": "1/2"})

                # A matching earlier step is insufficient if the final equality differs.
                rows[0]["text"] = "1 / 4 + 1 / 4 = 1 / 2\n1 + 1 = 2"
                result = rank(suite, "Public prompt", rows)
                self.assertEqual((result["selected_index"], result["reason"]), (1, "fallback_vote"))

    def test_unparseable_answer_and_unverified_claim_do_not_promote(self):
        for suite in ("gsm8k", "math500"):
            with self.subTest(suite=suite):
                rows = [candidate("1/0", text="1 + 1 = 2"),
                        candidate("2", text="1 + 1 = 2\nx = 2"),
                        candidate("3"), candidate("3")]
                result = rank(suite, "Public prompt", rows)
                self.assertEqual((result["selected_index"], result["reason"]), (2, "fallback_vote"))
                checks = [entry["verification"] for entry in result["candidates"]]
                self.assertEqual(checks[0]["reason"], "unparseable_answer")
                self.assertEqual(checks[1]["status"], "unverifiable")

    def test_labels_do_not_affect_tie_or_appear_in_provenance(self):
        rows = [candidate("50"), candidate("5", text="2 + 3 = 5"), candidate("6", text="2 * 3 = 6")]
        for correct, expected in ((True, "5"), (False, "6")):
            for row in rows:
                row.update(correct=correct, expected=expected, reference={"held_out": expected})
            result = rank("gsm8k", "Public prompt", rows)
            self.assertEqual((result["status"], result["selected_index"], result["answer"]), ("tie", None, None))
            self.assertEqual([group["indices"] for group in result["groups"]], [[1], [2]])
            for entry in result["candidates"]:
                self.assertFalse({"correct", "expected", "reference"} & entry["provenance"].keys())

    def test_missing_public_examples_fall_back_to_vote(self):
        a, b = candidate("def f(): return 1"), candidate("def f(): return 2")
        result = rank("mbpp", "No executable example.\n\nDefine `f`. Return only Python code.", [a, b, a])
        self.assertEqual((result["selected_index"], result["reason"]), (0, "fallback_vote"))
        self.assertEqual([entry["verification"]["status"] for entry in result["candidates"]],
                         ["insufficient_evidence"] * 3)

    def test_public_evidence_and_inconclusive_fallback(self):
        a, b = candidate("def f(): return 1"), candidate("def f(): return 2")
        for states, expected in (
            (["failed", "passed", "failed"], ("selected", 1, "verified_vote")),
            (["timeout", "failed", "infrastructure_error"], ("selected", 0, "fallback_vote")),
            (["failed", "timeout", "failed"], ("abstain", None, "inconclusive_public_examples")),
            (["failed", "failed", "failed"], ("abstain", None, "no_eligible_candidate")),
        ):
            with self.subTest(states=states), patch(
                "quality_rank.quality_public.verify",
                side_effect=[dict(status=state, evidence={"source": "prompt", "checks": 1}) for state in states],
            ) as verify:
                result = rank("mbpp", "Rendered prompt", [a, b, a])
                self.assertEqual((result["status"], result["selected_index"], result["reason"]), expected)
                self.assertEqual([call.args for call in verify.call_args_list], [
                    ("mbpp", "Rendered prompt", row["answer"]) for row in (a, b, a)
                ])

    def test_empty_or_incomplete_pool_abstains_without_running_checks(self):
        for rows in ([], [candidate("", finish_reason="stop"), candidate("5", finish_reason="length")]):
            with self.subTest(rows=rows), patch("quality_rank.quality_arithmetic.verify") as verify:
                result = rank("gsm8k", "", rows)
                self.assertEqual((result["status"], result["selected_index"]), ("abstain", None))
                self.assertEqual(result["verification_seconds"], 0)
                verify.assert_not_called()


if __name__ == "__main__":
    unittest.main()
