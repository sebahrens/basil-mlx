"""Adaptive budgets on scripted blocks and the pinned MLX checkpoint."""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from quality_adaptive import measure
from quality_metrics import measure as measure_fixed
from test_sampler_continuation import TestEngine


class ScriptedEngine(TestEngine):
    max_seq = 4096

    def __init__(self, script, prompt_tokens=4):
        super().__init__()
        self.script = script
        self.prompt_len = prompt_tokens
        self.last_context = None
        self.inf.seq_len = self.max_seq
        self.inf.align_block = self.B_sz
        self.inf.tokenizer = SimpleNamespace(
            ids={"think_end": 11}, prompt_ids=lambda prompt: [3] * self.prompt_len,
            generation_prompt=lambda tokens, think, align: tokens,
        )
        texts = {10: "<think>", 11: "</think>", 12: " work ", 13: "4"}
        self.inf.decode = lambda tokens: "".join(texts[token] for token in tokens)

    def forward_block(self, tokens, block, alpha, latent):
        if latent is None:
            self.last_context = tokens[0].tolist()
        rel = block * self.B_sz - self.prompt_len
        predicted = [self.script.get(rel + pos, 12) for pos in range(self.B_sz)]
        outputs = torch.tensor(predicted).expand_as(tokens)
        scores = torch.ones_like(tokens, dtype=torch.float32)
        return outputs, scores, torch.zeros_like(scores), scores.unsqueeze(-1)


class Adaptive(unittest.TestCase):
    def setUp(self):
        for fn, result in (("synchronize", None), ("random.seed", None),
                           ("reset_peak_memory", None), ("get_peak_memory", 0)):
            patcher = patch(f"mlx.core.{fn}", return_value=result)
            patcher.start()
            self.addCleanup(patcher.stop)

    def run_case(self, script, *, budget=13, prompt_tokens=4):
        engine = ScriptedEngine(script, prompt_tokens)
        result = measure(engine, "example", budget=budget, think=True, seed=42,
                         initial_budget=4, extension=4, answer_reserve=4)
        return result, engine

    def test_early_completion_matches_fixed(self):
        result, engine = self.run_case({0: 10, 2: 11, 3: 13, 4: 1})
        fixed = measure_fixed(engine, "example", budget=13, think=True, seed=42)
        for key in ("answer", "tokens", "reasoning_tokens", "answer_tokens",
                    "passes", "nodes", "accepted", "finish_reason"):
            self.assertEqual(result[key], fixed[key], key)
        self.assertEqual(result["answer"], "4")
        self.assertEqual(result["stop_reason"], "completed")
        self.assertIsNone(result["forced_terminator_at"])

    def test_force_close_once_then_complete(self):
        result, engine = self.run_case({0: 10, 9: 13, 10: 1})
        self.assertEqual(result["answer"], "4")
        self.assertEqual(engine.last_context[0], 11)
        self.assertEqual(engine.resets, 1)
        self.assertEqual(result["tokens"], 10)
        self.assertEqual(result["thought_close_at"], 9)
        self.assertEqual(result["forced_terminator_at"], 9)
        self.assertEqual(result["answer_tokens"], 1)
        self.assertEqual([row["action"] for row in result["decisions"]],
                         ["extend_reasoning", "force_terminator", "stop"])
        self.assertEqual(result["decisions"][1]["answer_capacity"], 4)

    def test_short_budget_cannot_reserve(self):
        result, _ = self.run_case({0: 10}, budget=3)
        self.assertEqual(result["tokens"], 3)
        self.assertEqual(result["stop_reason"], "missing_thought_terminator")
        self.assertEqual(result["decisions"][0]["action"], "reserve_unavailable")

    def test_context_ceiling_and_incomplete_answer(self):
        result, engine = self.run_case({0: 10, 9: 13}, budget=768, prompt_tokens=4080)
        self.assertEqual(result["prompt_tokens"] + result["tokens"], 4096)
        self.assertEqual(result["effective_budget"], 16)
        self.assertEqual(result["finish_reason"], "context_length")
        self.assertEqual(result["remaining_cap"], 0)
        self.assertEqual(result["stop_reason"], "incomplete_answer")
        self.assertEqual(len(engine.extended), 4092)
        self.assertEqual(engine.extended[4080:].count(11), 1)


@unittest.skipUnless(os.environ.get("BASIL_REAL_MLX") == "1", "requires local MLX checkpoint")
class RealAdaptive(unittest.TestCase):
    def test_forced_marker_with_one_session(self):
        from basil_mlx import MLXEngine

        engine = MLXEngine()
        result = measure(
            engine, "Work out 328 times 872, and explain your calculation.",
            budget=65, think=True, seed=42, initial_budget=32, extension=32,
            answer_reserve=32,
        )
        self.assertLessEqual(result["tokens"], 65)
        self.assertEqual(result["thought_close_at"], 33)
        self.assertEqual(result["forced_terminator_at"], 33)
        self.assertGreater(result["answer_tokens"], 0)


if __name__ == "__main__":
    unittest.main()
