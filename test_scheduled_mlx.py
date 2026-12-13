"""Verify lazy cache scheduling and seeded parity with synchronous MLX."""

import unittest
from unittest.mock import patch

import mlx.core as mx
import torch

from fused_mlx import FusedEngine
from scheduled_mlx import ScheduledEngine


@unittest.skipUnless(mx.metal.is_available(), "requires Apple Metal")
class ScheduledEngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(mx.set_default_device, mx.default_device())
        cls.fused = FusedEngine(fuse_adaln=True)
        cls.scheduled = ScheduledEngine()
        cls.block = cls.fused.B_sz
        cls.tokens = torch.arange(6 * cls.block).reshape(1, -1) + 16

    def setUp(self):
        self.fused.reset_cache()
        self.scheduled.reset_cache()

    def assert_forward_equal(self, actual, expected):
        for left, right in zip(actual[:3], expected[:3], strict=True):
            self.assertTrue(torch.equal(left, right))
        self.assertTrue(mx.array_equal(actual[3], expected[3]).item())

    def test_prefill_chains_to_first_forward_and_preserves_cache(self):
        prefix = 2 * self.block
        tokens = self.tokens[:, prefix:prefix + self.block]
        alpha = torch.full((1, 1), 0.75)
        mx.random.seed(42)
        self.assertEqual(self.fused.extend_cache(self.tokens, prefix), 2)
        expected = self.fused.forward_block(tokens, 2, alpha, None)
        expected_next = self.fused.forward_block(tokens, 2, alpha, expected[3])

        mx.random.seed(42)
        with patch.object(mx, "eval", wraps=mx.eval) as evaluate:
            self.assertEqual(self.scheduled.extend_cache(self.tokens, self.block), 1)
            self.assertEqual(self.scheduled.extend_cache(self.tokens, prefix), 1)
            self.assertEqual(self.scheduled.extend_cache(self.tokens, prefix), 0)
            self.assertEqual(self.scheduled.cache_len, prefix)
            evaluate.assert_not_called()
            actual = self.scheduled.forward_block(tokens, 2, alpha, None)
            evaluate.assert_called_once()
        actual_next = self.scheduled.forward_block(tokens, 2, alpha, actual[3])

        self.assert_forward_equal(actual, expected)
        self.assert_forward_equal(actual_next, expected_next)
        cache_equal = [
            mx.array_equal(left, right)
            for actual_pair, expected_pair in zip(self.scheduled.cache, self.fused.cache, strict=True)
            for left, right in zip(actual_pair, expected_pair, strict=True)
        ]
        self.assertTrue(mx.all(mx.stack(cache_equal)).item())

    def test_long_prefill_is_bounded_and_reset_discards_pending_writes(self):
        prefix = 5 * self.block
        alpha = torch.full((1, 1), 0.75)
        next_tokens = self.tokens[:, prefix:]
        mx.random.seed(42)
        self.fused.extend_cache(self.tokens, prefix)
        expected = self.fused.forward_block(next_tokens, 5, alpha, None)

        mx.random.seed(42)
        with patch.object(mx, "eval", wraps=mx.eval) as evaluate:
            self.assertEqual(self.scheduled.extend_cache(self.tokens, prefix), 5)
            evaluate.assert_called_once()
            actual = self.scheduled.forward_block(next_tokens, 5, alpha, None)
            self.assertEqual(evaluate.call_count, 2)
            self.assertEqual(self.scheduled.extend_cache(self.tokens, prefix + self.block), 1)
            self.scheduled.reset_cache()
            self.assertEqual(self.scheduled.cache_len, 0)
            self.assertTrue(all(slot is None for slot in self.scheduled.cache))
            self.assertEqual(evaluate.call_count, 2)
        self.assert_forward_equal(actual, expected)

        tokens = self.tokens[:, :self.block]
        self.fused.reset_cache()
        mx.random.seed(43)
        actual = self.scheduled.forward_block(tokens, 0, alpha, None)
        mx.random.seed(43)
        expected = self.fused.forward_block(tokens, 0, alpha, None)
        self.assert_forward_equal(actual, expected)


if __name__ == "__main__":
    unittest.main()
