"""Committed-boundary continuation checks for the gated sampler."""
import os
import unittest
from dataclasses import replace
from types import SimpleNamespace

import torch

from basil_infer import samplers


class TestEngine:
    device = torch.device("cpu")
    B_sz = 4
    buckets = (1, 4)
    max_seq = 64
    hidden_size = 1

    def __init__(self, eos_block=None):
        self.eos_block = eos_block
        self.inf = SimpleNamespace(
            pad_id=0, stop_id=1, vocab_size=32, device=self.device,
            noise=SimpleNamespace(alpha_t=lambda steps: steps),
        )
        self.resets = 0

    def reset_cache(self):
        self.resets += 1
        self.cache_len = 0
        self.extended = []

    def extend_cache(self, tokens, target):
        start = self.cache_len
        self.extended.extend(tokens[0, start:target].tolist())
        self.cache_len = target
        return (target - start) // self.B_sz

    def forward_block(self, tokens, block, alpha, latent):
        assert self.cache_len == block * self.B_sz
        predictions = torch.randint(2, self.inf.vocab_size, tokens.shape)
        if block == self.eos_block:
            predictions[:, 2] = self.inf.stop_id
        scores = torch.ones(tokens.shape)
        return predictions, scores, torch.zeros_like(scores), scores.unsqueeze(-1)


class Continuation(unittest.TestCase):
    def run_engine(self, engine, prompt, budget, callback=None):
        torch.manual_seed(24)
        tokens, stats = samplers.generate_gated_orderfree(
            engine, prompt, max_new_tokens=budget, on_block=callback,
            **samplers.DECODE_PRESETS["gated_of"][1],
        )
        return tokens, replace(stats, elapsed_s=0)

    def check_resume(self, engine, prompt, budget, reason):
        direct = self.run_engine(engine, prompt, budget)
        checkpoints = []

        def resume(tokens):
            checkpoints.append(tokens)
            self.assertEqual((len(prompt) + len(tokens)) % engine.B_sz, 0)
            return samplers.BlockDecision()

        continued = self.run_engine(engine, prompt, budget, resume)
        self.assertEqual(continued, direct)
        self.assertEqual(continued[1].finish_reason, reason)
        self.assertTrue(checkpoints)
        self.assertEqual(checkpoints, sorted(set(checkpoints), key=len))
        for committed in checkpoints:
            self.assertEqual(tuple(continued[0][:len(committed)]), committed)

    def test_partial_prompt_and_final_block(self):
        engine = TestEngine()
        self.check_resume(engine, [4, 5, 6], 10, "length")
        self.assertEqual(engine.resets, 2)
        self.assertEqual(len(engine.extended), 12)

    def test_eos_before_budget(self):
        self.check_resume(TestEngine(eos_block=2), [4, 5, 6], 25, "stop")

    def test_cancel_then_reset(self):
        engine = TestEngine()
        prompt = [4, 5, 6]
        direct, _ = self.run_engine(engine, prompt, 14)
        tokens, stats = self.run_engine(
            engine, prompt, 14, lambda _: samplers.BlockDecision(continue_generation=False),
        )
        self.assertEqual(tokens, direct[:1])
        self.assertEqual(stats.finish_reason, "cancelled")
        self.assertEqual(engine.resets, 2)
        self.assertEqual(self.run_engine(engine, prompt, 14)[0], direct)
        self.assertEqual(engine.resets, 3)

    @unittest.skipUnless(os.environ.get("BASIL_REAL_MLX") == "1", "requires local MLX checkpoint")
    def test_real_mlx(self):
        import mlx.core as mx

        from basil_mlx import MLXEngine

        engine = MLXEngine()
        prompt = engine.inf.build_prompt("Write the numbers from 1 to 50 separated by commas.", 69,
                                         think=False)
        reference = []
        checkpoints = []

        def resume(committed):
            checkpoints.append(committed)
            return samplers.BlockDecision()

        for callback in (None, resume):
            mx.random.seed(24)
            reference.append(self.run_engine(engine, prompt, 69, callback))
        self.assertEqual(*reference)
        self.assertTrue(checkpoints)
        self.assertEqual(tuple(reference[0][0][:len(checkpoints[-1])]), checkpoints[-1])


if __name__ == "__main__":
    unittest.main()
