import unittest

from quality_arithmetic import verify


class VerificationTests(unittest.TestCase):
    def test_exact_arithmetic_and_supported_claim_formats(self):
        result = verify(
            "The decimals satisfy $0.1 + 0.2 = 3/10$.\n"
            "Next, <<2 × (3 - 1) = 4>>.\n"
            "(-2)**3 / 4 = -2 = -2.00\n"
            "Finally, \\(1 / 3 + 1 / 6 = .5\\)."
        )
        self.assertEqual(result["status"], "verified")
        self.assertEqual([row["values"] for row in result["evidence"]],
                         [["3/10", "3/10"], ["4", "4"], ["-2", "-2", "-2"], ["1/2", "1/2"]])

    def test_contradiction_survives_true_and_unsupported_steps(self):
        result = verify("2 + 2 = 4\nx = 5\n1/3 = .333\n6 - 4 = 2")
        self.assertEqual(result["status"], "contradiction")
        self.assertEqual(result["evidence"][2],
                         {"claim": "1/3 = .333", "status": "contradiction", "values": ["1/3", "333/1000"]})

    def test_invalid_claims_are_unverifiable(self):
        for text, reason in (
            (r"__import__('os').getcwd() = 1", "unsupported_expression"),
            ("sum([1, 2, 3]) = 6", "unsupported_expression"),
            ("x + 1 = 2", "unsupported_expression"),
            ("1 // 2 = 0", "unsupported_operator"),
            ("2 + = 3", "invalid_syntax"),
            ("1 / 0 = 0", "division_by_zero"),
            ("2 = ", "missing_expression"),
            ("2 # trailing prose = 2", "unsupported_expression"),
        ):
            with self.subTest(text=text):
                result = verify(text)
                self.assertEqual(result["status"], "unverifiable")
                self.assertEqual(result["evidence"][0]["reason"], reason)

    def test_complexity_limits(self):
        for text, reason in (
            ("2**1000 = 1", "power_limit"),
            (f"({'9' * 50})**16 = 1", "numeric_limit"),
            ("+".join(["1"] * 34) + " = 34", "complexity_limit"),
            ("1=1\n" * 33, "claim_limit"),
            (" " * 16_385, "text_limit"),
        ):
            with self.subTest(text=text):
                result = verify(text)
                self.assertEqual(result["status"], "unverifiable")
                self.assertEqual(result["evidence"][0]["reason"], reason)

    def test_no_proof_for_a_plain_answer_or_mixed_claims(self):
        self.assertEqual(verify("Final answer: 42"), {"status": "unverifiable", "evidence": []})
        self.assertEqual(verify("1 + 1 = 2\nx = 7")["status"], "unverifiable")


if __name__ == "__main__":
    unittest.main()
