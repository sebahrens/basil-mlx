"""Check Swift gated sampling against the existing sampler's forward trace."""

from dataclasses import replace
import os
import unittest

import mlx.core as mx
import numpy as np
import torch

from basil_infer.samplers import BlockDecision, generate_gated_orderfree
from basil_mlx import MLXEngine, make_engine
from swift_mlx import generate_swift
from test_sampler_continuation import TestEngine


class TracedMLXEngine(TestEngine):
    native_latent = True
    forward_block = MLXEngine.forward_block
    max_seq = 32

    def __init__(self, eos_block=None):
        super().__init__(eos_block)
        self.inf.noise.alpha_t = lambda t: 1.01 - t
        self.forwards = []
        self.rng = np.random.default_rng(17)

    def backbone(self, tokens, offset, sigma, latent):
        self.forwards.append((tokens.tolist(), sigma.astype(mx.float32).tolist(),
                              None if latent is None else latent.tolist()))
        assert self.cache_len == offset
        shape = tokens.shape
        drawn = self.rng.integers(2, 7, size=shape, dtype=np.int32)
        if offset // self.B_sz == self.eos_block:
            drawn[:, 2] = self.inf.stop_id
        # Include score ties, out-of-order candidates and varying entropy.
        scores = self.rng.integers(1, 13, size=shape).astype(np.float32) / 13
        entropy = self.rng.choice(np.array([.1, .35, .6, 1.1], dtype=np.float32), size=shape)
        rows = mx.arange(shape[0]).reshape(shape[0], 1, 1) + 10 * len(self.forwards)
        return tuple(map(mx.array, (drawn, scores, entropy))), rows

    def linear(self, name, result):
        return result

    def reduce_logits(self, logits):
        return logits


class SwiftSamplerTests(unittest.TestCase):
    def paired(self, engines, prompt, *, seed=42, **options):
        results = []
        for engine, generate in zip(engines, (generate_gated_orderfree, generate_swift), strict=True):
            torch.manual_seed(seed)
            mx.random.seed(seed)
            tokens, stats = generate(engine, prompt, **options)
            results.append((tokens, replace(stats, elapsed_s=0)))
        self.assertEqual(*results)
        return results[1]

    def test_matches_forward_trace_across_blocks(self):
        for cap in (0, 1, 3):
            for early_stop in (False, True):
                with self.subTest(cap=cap, early_stop=early_stop):
                    engines = [TracedMLXEngine(eos_block=4), TracedMLXEngine(eos_block=4)]
                    for engine in engines:
                        engine.buckets = (cap + 1,)
                    _, stats = self.paired(
                        engines, [5] * 7, max_new_tokens=23, k_min=1, k_max=4,
                        tau_free=.75, gamma_free=.75, max_free=16, early_stop=early_stop,
                    )
                    self.assertEqual(stats.finish_reason, "stop")
                    self.assertEqual(engines[0].forwards, engines[1].forwards)
                    self.assertEqual(engines[0].extended, engines[1].extended)

    def test_fixed_prefix_and_cancellation(self):
        engines = [TracedMLXEngine(), TracedMLXEngine()]

        def resume(committed):
            if len(committed) == 1:
                return BlockDecision(next_prefix=(27, 28))
            return BlockDecision(continue_generation=False)

        tokens, stats = self.paired(engines, [5] * 3, max_new_tokens=16, on_block=resume)
        self.assertEqual(tokens[1:3], [27, 28])
        self.assertEqual(stats.finish_reason, "cancelled")
        self.assertEqual(engines[0].forwards, engines[1].forwards)

    @unittest.skipUnless(os.environ.get("BASIL_REAL_MLX") == "1", "requires local MLX checkpoint")
    def test_real_fused_adaln_cap_one(self):
        engine = make_engine("fused-adaln")
        engine.buckets = (2,)
        prompts = (
            ("Compute 7 * 13.", False),
            ("Write the numbers from 1 to 50 separated by commas.", True),
        )
        for seed in (42, 43):
            for text, think in prompts:
                with self.subTest(seed=seed, think=think):
                    prompt = engine.inf.build_prompt(text, 69, think=think)
                    self.paired((engine, engine), prompt, seed=seed, max_new_tokens=69,
                                tau_free=.75, gamma_free=.75, max_free=16, early_stop=think)


if __name__ == "__main__":
    unittest.main()
