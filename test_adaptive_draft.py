import unittest

from adaptive_draft import DraftPolicy


class DraftPolicyTests(unittest.TestCase):
    def test_cap_grows_to_maximum_with_sustained_full_acceptance(self):
        policy = DraftPolicy()
        for width in (3, 5, 7, 9, 11):
            with self.subTest(width=width):
                self.assertEqual(policy.cap, width)
                for _ in range(2):
                    policy.observe(width, width)
                    self.assertEqual(policy.cap, width)
                policy.observe(width, width)
                self.assertEqual(policy.cap, min(11, width + 2))

    def test_cap_shrinks_to_minimum_with_sustained_waste(self):
        policy = DraftPolicy()
        for _ in range(12):
            policy.observe(policy.cap, policy.cap)

        for width in (11, 9, 7, 5, 3):
            with self.subTest(width=width):
                self.assertEqual(policy.cap, width)
                policy.observe(width, 0)
                self.assertEqual(policy.cap, width)
                policy.observe(width, 0)
                self.assertEqual(policy.cap, max(3, width - 2))

    def test_near_miss_interrupts_growth_without_shrinking(self):
        policy = DraftPolicy()
        for _ in range(3):
            policy.observe(3, 3)

        for _ in range(2):
            policy.observe(5, 5)
        for _ in range(4):
            policy.observe(5, 4)
        for _ in range(2):
            policy.observe(5, 5)
            self.assertEqual(policy.cap, 5)

        policy.observe(5, 5)
        self.assertEqual(policy.cap, 7)

    def test_full_acceptance_interrupts_shrinkage(self):
        policy = DraftPolicy()
        for _ in range(3):
            policy.observe(3, 3)

        policy.observe(5, 3)
        policy.observe(5, 5)
        policy.observe(5, 3)
        self.assertEqual(policy.cap, 5)
        policy.observe(5, 3)
        self.assertEqual(policy.cap, 3)

    def test_short_drafts_do_not_bias_full_width_history(self):
        policy = DraftPolicy()
        policy.observe(3, 3)
        for _ in range(3):
            policy.observe(2, 2)
        self.assertEqual(policy.cap, 3)
        policy.observe(3, 3)
        self.assertEqual(policy.cap, 3)
        policy.observe(3, 3)
        self.assertEqual(policy.cap, 5)

        for _ in range(3):
            policy.observe(4, 0)
            policy.observe(1, 0)
            policy.observe(0, 0)
        self.assertEqual(policy.cap, 5)
        policy.observe(5, 0)
        policy.observe(1, 1)
        policy.observe(5, 0)
        self.assertEqual(policy.cap, 3)

    def test_new_request_has_fresh_width_and_history(self):
        previous = DraftPolicy()
        for _ in range(5):
            previous.observe(previous.cap, previous.cap)

        current = DraftPolicy()
        self.assertEqual(current.cap, 3)
        current.observe(3, 3)
        self.assertEqual(current.cap, 3)
        self.assertEqual(previous.cap, 5)
        previous.observe(5, 5)
        self.assertEqual(previous.cap, 7)


if __name__ == "__main__":
    unittest.main()
