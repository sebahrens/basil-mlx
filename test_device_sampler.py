"""Seeded gated sampler parity with a small MLX engine and real Metal decisions."""

import unittest
from dataclasses import fields
from types import SimpleNamespace

import mlx.core as mx
import torch

from basil_infer.model import LogLinearNoise
from basil_infer.samplers import BlockDecision, DECODE_PRESETS, HybridStats, generate_gated_orderfree
from device_sampler import _initial_width, generate_device


class _Engine:
    B_sz = 8
    buckets = (1, 6)
    max_seq = 32
    device = torch.device("cpu")
    native_latent = True

    def __init__(self, *, stop_block=None, profile="mixed", min_parallel_tokens=None):
        self.inf = SimpleNamespace(pad_id=1, stop_id=0, vocab_size=64, noise=LogLinearNoise(),
                                   device=self.device)
        self.min_parallel_tokens = min_parallel_tokens
        self.stop_block = stop_block
        self.profile = profile
        self.resets = 0

    def reset_cache(self):
        self.cache = mx.array(0)
        self.cache_len = 0
        self.resets += 1
        self.calls = []
        self.prefills = []

    def extend_cache(self, x0, target):
        self.prefills.append(target)
        start = self.cache_len
        while self.cache_len < target:
            lo = self.cache_len
            self.backbone(mx.array(x0[:, lo:lo + self.B_sz].numpy()), lo, mx.zeros((1, 1)), write=True)
            mx.eval(self.cache)
            self.cache_len += self.B_sz
        return (target - start) // self.B_sz

    def backbone(self, tokens, offset, sigma, latent=None, write=False):
        self.calls.append((offset, write, tokens, sigma.astype(mx.float32), latent))
        random = mx.random.randint(0, 700, tokens.shape)
        context = mx.sum(tokens, axis=1, keepdims=True) + self.cache
        if write:
            self.cache = context.sum() + random.sum()
            return None, None

        previous = 0 if latent is None else latent[:, :1, 0]
        next_latent = ((context + random + previous) % 701)[..., None]
        cols = mx.arange(self.B_sz)
        if self.profile == "threshold":
            score = mx.broadcast_to(mx.array([.5, .82, .75, .75, .8, .75, .7, .7]), tokens.shape)
            entropy = mx.broadcast_to(mx.array([.15, .12, .04, .08, .15, .8, 1.2, 1.2]), tokens.shape)
            drawn = mx.broadcast_to(cols + 10, tokens.shape)
        else:
            stable = (cols + offset + self.cache) % (self.inf.vocab_size - 2) + 2
            drawn = mx.where((random + previous) % 5 == 0,
                             (stable + tokens) % (self.inf.vocab_size - 2) + 2, stable)
            score = (random % 5) * .125
            entropy = mx.where(random % 5 == 0, 1.4, (random % 8) * .03125)
        if offset // self.B_sz == self.stop_block:
            drawn = mx.where(cols == 2, self.inf.stop_id, drawn)
            score = mx.where(cols <= 2, 1.0 - (2 - cols) * .01, score)
        return (drawn, score, entropy), next_latent

    def linear(self, name, x):
        assert name == "output"
        return x

    def reduce_logits(self, predictions):
        return predictions

    def forward_block(self, tokens, index, alpha, latent):
        sigma = -mx.log(mx.array(alpha.numpy())).astype(mx.bfloat16)
        predictions, next_latent = self.backbone(mx.array(tokens.numpy()), index * self.B_sz, sigma, latent)
        return (*(torch.tensor(array.tolist()) for array in predictions), next_latent)


class InitialWidthTests(unittest.TestCase):
    def test_fixed_and_data_dependent_widths(self):
        options = dict(k_min=3, k_max=5, max_free=4, free_gate=False, draft_gate=True, early_stop=False)
        self.assertEqual(_initial_width(1, 6, **options), 0)
        self.assertEqual(_initial_width(4, 6, **options), 3)
        self.assertIsNone(_initial_width(8, 6, **options))
        self.assertEqual(_initial_width(8, 6, **(options | {"draft_gate": False})), 6)
        self.assertIsNone(_initial_width(4, 6, **(options | {"free_gate": True})))
        self.assertIsNone(_initial_width(4, 6, **(options | {"early_stop": True})))


@unittest.skipUnless(mx.metal.is_available(), "requires Apple Metal")
class DeviceSamplerTests(unittest.TestCase):
    def setUp(self):
        old = mx.default_device()
        self.addCleanup(mx.set_default_device, old)
        mx.set_default_device(mx.gpu)

    def check_parity(self, prompt, budget, *, options=None, engine_options=None, seed=42):
        options = dict(DECODE_PRESETS["gated_of"][1]) | (options or {})
        engine = _Engine(**(engine_options or {}))
        legs = []
        for generate in (generate_gated_orderfree, generate_device):
            torch.manual_seed(seed)
            mx.random.seed(seed)
            tokens, stats = generate(engine, prompt, max_new_tokens=budget, **options)
            calls = [(offset, write, tokens.tolist(), sigma.tolist(), None if latent is None else latent.tolist())
                     for offset, write, tokens, sigma, latent in engine.calls] if engine.resets else []
            counters = {field.name: getattr(stats, field.name) for field in fields(HybridStats)
                        if field.name != "elapsed_s"}
            legs.append((tokens, counters, calls,
                         torch.randint(0, 1000, (8,)).tolist(), mx.random.randint(0, 1000, (8,)).tolist()))
        self.assertEqual(*legs)
        if engine.min_parallel_tokens is not None:
            target = len(prompt) // engine.B_sz * engine.B_sz
            self.assertEqual(engine.prefills, [target])
        self.assertEqual(stats.host_reads, stats.token_reads + stats.decision_reads)
        self.assertEqual(stats.host_bytes, stats.token_bytes + stats.decision_bytes)
        return tokens, stats

    def test_partial_prompt_prefill_and_context_limit(self):
        for seed in (42, 43, 44):
            with self.subTest(seed=seed):
                tokens, stats = self.check_parity(list(range(3, 22)), 20, seed=seed)
                self.assertEqual(len(tokens), 13)
                self.assertEqual(stats.finish_reason, "context_length")
                self.assertGreater(stats.total_draft_k, 0)

    def test_parallel_prefill_dispatch(self):
        tokens, stats = self.check_parity(
            [3] * 20, 9, engine_options={"min_parallel_tokens": 16},
        )
        self.assertEqual(len(tokens), 9)
        self.assertEqual(stats.token_reads, 2)
        self.assertEqual(stats.token_bytes, len(tokens) * 4)

    def test_compact_reads_for_static_and_dynamic_widths(self):
        _, stats = self.check_parity([], 8, options={"k_min": 2, "k_max": 2, "gamma_free": 0},
                                     engine_options={"profile": "threshold"})
        self.assertEqual(stats.decision_bytes, stats.decision_reads * 24)
        _, stats = self.check_parity([], 8)
        self.assertEqual(stats.decision_bytes, (stats.decision_reads - 1) * 24 + 8)

    def test_reject_invalid_kernel_dimensions(self):
        engine = _Engine()
        with self.assertRaisesRegex(ValueError, "nonnegative"):
            generate_device(engine, [], max_new_tokens=1, k_max=-1)
        engine.buckets = ()
        with self.assertRaisesRegex(ValueError, "positive verifier bucket"):
            generate_device(engine, [], max_new_tokens=1)

    def test_fixed_width_ties_and_thresholds(self):
        for mode in ("gated_of", "gated_of_nofree", "gated_of_strict", "self_of"):
            with self.subTest(mode=mode):
                tokens, stats = self.check_parity(
                    [], 17, options=DECODE_PRESETS[mode][1], engine_options={"profile": "threshold"},
                )
                self.assertEqual(len(tokens), 17)
                self.assertEqual(stats.finish_reason, "length")
                self.assertGreater(stats.total_draft_k, 0)

    def test_early_stop_uses_committed_prefix(self):
        prompt = [5] * 8
        options = dict(k_min=0, k_max=0, gamma_free=0)
        engine_options = {"stop_block": 1}
        full, full_stats = self.check_parity(prompt, 10, options=options, engine_options=engine_options)
        early, early_stats = self.check_parity(prompt, 10, options=options | {"early_stop": True},
                                               engine_options=engine_options)
        self.assertEqual(early, full)
        self.assertEqual(len(early), 2)
        self.assertEqual(early_stats.finish_reason, "stop")
        self.assertLess(early_stats.total_accepted, full_stats.total_accepted)

    def test_continuation_prefix_cancel_and_zero_budget(self):
        def resume(tokens):
            if len(tokens) > 8:
                return BlockDecision(continue_generation=False)
            return BlockDecision(next_prefix=(39, 40))

        tokens, stats = self.check_parity([4, 5], 23, options={"on_block": resume})
        self.assertEqual(tokens[6:8], [39, 40])
        self.assertEqual(stats.finish_reason, "cancelled")
        tokens, stats = self.check_parity([4, 5], 0)
        self.assertEqual(tokens, [])
        self.assertEqual(stats.forward_passes, 0)


if __name__ == "__main__":
    unittest.main()
