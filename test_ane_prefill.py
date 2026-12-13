"""Core ML to MLX cache handoff tests, with an opt-in checkpoint test."""

import os
import unittest
from unittest.mock import patch

import mlx.core as mx
import numpy as np
import torch

from ane_prefill import AnePrefillEngine
from fast_mlx import FastEngine


class StubCoreML:
    def __init__(self, slots):
        self.slots = slots
        self.prefix_capacity = 128
        self.targets = []
        self.invalid_slot = None
        self.reset_cache()

    def extend_cache(self, x0, target_len):
        self.targets.append(target_len)
        self.cache_len = target_len
        shape = (1, 32, self.prefix_capacity, 64)
        prefix = slice(None, target_len)
        self.cache = [
            (np.full(shape, slot + 1, dtype=np.float16)[:, :, prefix],
             np.full(shape, -(slot + 1), dtype=np.float16)[:, :, prefix])
            for slot in range(self.slots)
        ]
        if self.invalid_slot is not None:
            self.cache[self.invalid_slot] = None
        return target_len // 32

    def reset_cache(self):
        self.cache_len = 0
        self.cache = [None] * self.slots


class AnePrefillTests(unittest.TestCase):
    def setUp(self):
        engine = AnePrefillEngine.__new__(AnePrefillEngine)
        engine.schedule = [(2, 0), (2, 1)]
        engine.B_sz = 32
        engine.max_seq = 128
        empty = mx.zeros((1, 32, 0, 64), dtype=mx.bfloat16)
        engine.empty_cache = (empty, empty)
        engine._coreml = StubCoreML(len(engine.schedule))
        engine.reset_cache()
        self.engine = engine
        self.tokens = torch.zeros((1, engine.max_seq), dtype=torch.long)

    def test_transfers_each_execution_slot_and_releases_coreml_kv(self):
        engine = self.engine
        self.assertEqual(engine.extend_cache(self.tokens, 64), 2)
        self.assertEqual(engine.cache_len, 64)
        for slot, (key, value) in enumerate(engine.cache):
            for tensor, expected in ((key, slot + 1), (value, -(slot + 1))):
                self.assertEqual(tensor.shape, (1, 32, 64, 64))
                self.assertEqual(tensor.dtype, mx.bfloat16)
                self.assertTrue(mx.all(tensor == expected).item())
        self.assertEqual(engine._coreml.cache, [None, None])
        self.assertEqual(engine.extend_cache(self.tokens, 64), 0)
        with patch.object(FastEngine, "extend_cache", return_value=1) as extend:
            self.assertEqual(engine.extend_cache(self.tokens, 96), 1)
            extend.assert_called_once_with(self.tokens, 96)
        self.assertEqual(engine._coreml.targets, [64])

        engine.reset_cache()
        self.assertEqual(engine.cache, [None, None])
        self.assertEqual(engine.extend_cache(self.tokens, 32), 1)
        self.assertEqual(engine._coreml.targets, [64, 32])

    def test_prefill_beyond_the_coreml_capacity_continues_from_bridged_kv(self):
        engine = self.engine
        engine._coreml.prefix_capacity = 64

        def extend(tokens, target_len):
            self.assertIs(tokens, self.tokens)
            self.assertEqual(engine.cache_len, 64)
            self.assertEqual(engine.cache[0][0].shape[2], 64)
            engine.cache_len = target_len
            return 2

        with patch.object(FastEngine, "extend_cache", side_effect=extend):
            self.assertEqual(engine.extend_cache(self.tokens, 128), 4)
        self.assertEqual(engine.cache_len, 128)
        self.assertEqual(engine._coreml.targets, [64])

    def test_short_prompt_starts_and_commits_on_mlx(self):
        engine = self.engine
        self.assertEqual(engine.extend_cache(self.tokens, 0), 0)
        with patch.object(FastEngine, "forward_block", return_value="prediction") as forward:
            self.assertEqual(engine.forward_block("tokens", 0, "alpha", None), "prediction")
            forward.assert_called_once_with("tokens", 0, "alpha", None)
        with patch.object(FastEngine, "extend_cache", return_value=1) as extend:
            self.assertEqual(engine.extend_cache(self.tokens, 32), 1)
            extend.assert_called_once_with(self.tokens, 32)
        self.assertEqual(engine._coreml.targets, [])

    def test_invalid_cache_is_discarded_and_prefill_can_be_retried(self):
        engine = self.engine
        with self.assertRaisesRegex(ValueError, "complete clean blocks"):
            engine.extend_cache(self.tokens, 31)
        engine._coreml.invalid_slot = 1
        with self.assertRaisesRegex(RuntimeError, "execution slot 1"):
            engine.extend_cache(self.tokens, 64)
        self.assertEqual(engine.cache, [None, None])
        self.assertEqual(engine.cache_len, 0)
        self.assertEqual(engine._coreml.cache_len, 0)
        engine._coreml.invalid_slot = None
        self.assertEqual(engine.extend_cache(self.tokens, 64), 2)

    def test_prefill_advances_the_mlx_recurrent_noise_stream(self):
        shape = (1, 32, 2048)
        mx.random.seed(42)
        expected = np.array(mx.random.normal(shape, dtype=mx.bfloat16).astype(mx.float16))
        next_expected = mx.random.normal(shape, dtype=mx.bfloat16)
        mx.eval(next_expected)
        mx.random.seed(42)
        actual = AnePrefillEngine._sample_recurrent_noise(shape)
        next_actual = mx.random.normal(shape, dtype=mx.bfloat16)
        np.testing.assert_array_equal(actual, expected)
        self.assertTrue(mx.all(next_actual == next_expected).item())


@unittest.skipUnless(os.environ.get("BASIL_TEST_ANE") == "1", "Requires cached Core ML and MLX models")
class AnePrefillInferenceTests(unittest.TestCase):
    def test_coreml_prefix_is_used_and_preserved_by_mlx(self):
        engine = AnePrefillEngine(cache_dir=os.environ.get("BASIL_TEST_ANE_CACHE"))
        prompt = "A warehouse inventory recorded 42 crates. " * 12 + "How many crates were recorded?"
        ids = engine.inf.build_prompt(prompt, 32, think=False)
        block = engine.B_sz
        prefix = 2 * block
        tokens = torch.tensor(ids[:prefix + block])[None]
        self.assertEqual(tokens.shape[1], prefix + block)

        mx.random.seed(42)
        self.assertEqual(FastEngine.extend_cache(engine, tokens, prefix), 2)
        expected = engine.cache[0]
        engine.reset_cache()
        mx.random.seed(42)
        self.assertEqual(engine.extend_cache(tokens, prefix), 2)
        transferred = engine.cache.copy()
        for actual, reference in zip(transferred[0], expected, strict=True):
            error = actual.astype(mx.float32) - reference.astype(mx.float32)
            self.assertLess(mx.sqrt(mx.mean(mx.square(error))).item(), 0.1)

        alpha = engine.inf.noise.alpha_t(torch.ones(1, 1))
        with patch.object(engine, "_prefill_backend", side_effect=AssertionError("unexpected prefill")):
            mx.random.seed(57)
            top, confidence, entropy, latent = engine.forward_block(tokens[:, prefix:], 2, alpha, None)
            self.assertEqual(top.shape, (1, block))
            self.assertTrue(torch.isfinite(confidence).all() and torch.isfinite(entropy).all())

            engine.cache = [None] * len(engine.schedule)
            mx.random.seed(57)
            _, _, _, uncached = engine.forward_block(tokens[:, prefix:], 2, alpha, None)
            self.assertTrue(mx.all(mx.isfinite(latent)).item())
            self.assertTrue(mx.any(latent != uncached).item())

            engine.cache = transferred.copy()
            self.assertEqual(engine.extend_cache(tokens, prefix + block), 1)
            for old, new in zip(transferred, engine.cache, strict=True):
                for before, after in zip(old, new, strict=True):
                    self.assertEqual(after.shape[2], prefix + block)
                    self.assertTrue(mx.all(after[:, :, :prefix] == before).item())


if __name__ == "__main__":
    unittest.main()
