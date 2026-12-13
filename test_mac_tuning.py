"""Integration checks for the opt-in Mac sampler and CLI paths."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import unittest
from unittest.mock import patch

import torch

from basil_mlx import configure_gated, decode, main, make_engine
from benchmark_mac_tuning import summarize
from test_sampler_continuation import TestEngine


class MacTuning(unittest.TestCase):
    def test_default_and_tsd_factory(self):
        with patch("basil_mlx.make_engine") as load, patch("basil_mlx.generate") as generate:
            generate.return_value = ("4", type("Stats", (), {"tokens": 1, "elapsed_s": 0.1}))
            with redirect_stdout(StringIO()):
                # A real engine has no custom decoder by default.
                load.return_value = TestEngine()
                main(["2+2"])
            load.assert_called_once_with("baseline", checkpoint="base")
            generate.assert_called_once_with(load.return_value, "2+2", mode="gated_of",
                                             think=False, max_new_tokens=64)
        with patch("hybrid_mlx.HybridEngine") as constructor:
            make_engine("hybrid", checkpoint="tsd")
            constructor.assert_called_once_with(checkpoint="tsd")

    def test_reject_incompatible_options_before_loading(self):
        for flags in (["--adaptive-draft"], ["--device-sampler", "--engine", "shared"],
                      ["--engine", "hybrid", "--mode", "prefix_eb", "--device-sampler"],
                      ["--engine", "fast", "--adaptive-draft", "--draft-cap", "3"],
                      ["--engine", "fast", "--device-sampler", "--adaptive-draft"]):
            with self.subTest(flags=flags), redirect_stderr(StringIO()), patch("basil_mlx.make_engine") as load:
                with self.assertRaises(SystemExit) as error:
                    main(flags + ["2+2"])
                self.assertEqual(error.exception.code, 2)
                load.assert_not_called()

    def test_request_local_draft_feedback(self):
        from adaptive_draft import DraftPolicy
        class AgreeingEngine(TestEngine):
            def forward_block(self, tokens, block, alpha, latent):
                confidence = torch.ones_like(tokens, dtype=torch.float32)
                return torch.full_like(tokens, 2), confidence, confidence, confidence.unsqueeze(-1)

        engine = AgreeingEngine()
        engine.B_sz = 32
        engine.max_seq = 256
        engine.buckets = (1, 4, 8, 12)
        engine.inf.decode = lambda ids, **kw: str(ids)
        history = []

        class RecordingPolicy(DraftPolicy):
            def __init__(self):
                super().__init__()
                history.append([])

            def observe(self, proposed, accepted):
                history[-1].append((self.cap, proposed, accepted))
                super().observe(proposed, accepted)

        with patch("adaptive_draft.DraftPolicy", RecordingPolicy):
            configure_gated(engine, adaptive=True)
        for _ in range(2):
            decode(engine, [3] * 32, mode="gated_of", think=False, max_new_tokens=127)
        self.assertEqual(len(history), 2)
        self.assertEqual(history[0], history[1])
        self.assertEqual(history[0][0][0], 3)
        self.assertTrue(all(0 <= a <= m <= cap for cap, m, a in history[0]))
        self.assertGreater(max(c for c, _, _ in history[0]), 3)

    def test_mismatched_inputs_rejected(self):
        row = dict(variant="fast", case=1, seed=42, revision="a", prompt_sha256="abc", budget=128,
                   expected="4", tokens=1, seconds=1, correct=True, answer="4", finish_reason="stop",
                   peak_bytes=1, nodes=1)
        with redirect_stdout(StringIO()), self.assertRaisesRegex(ValueError, "prompt_sha256"):
            summarize([row, dict(row, variant="test", prompt_sha256="xyz")])

    def test_cli_routes_optimized_choices(self):
        from types import SimpleNamespace
        for flag, target in (("--device-sampler", "device_sampler.generate_device"),
                             ("--adaptive-draft", "basil_infer.samplers.generate_gated_orderfree")):
            with self.subTest(flag=flag), patch("basil_mlx.make_engine") as factory, \
                    patch(target, autospec=True) as sampler, redirect_stdout(StringIO()) as stdout:
                engine = TestEngine()
                engine.inf.build_prompt = lambda p, n, think: [1, 2]
                engine.inf.decode = lambda ids, **kw: "42"
                factory.return_value = engine
                sampler.return_value = ([5], SimpleNamespace(tokens=1, elapsed_s=0.1))
                main(["--engine", "hybrid", "--checkpoint", "tsd", flag, "question"])
                factory.assert_called_once_with("hybrid", checkpoint="tsd")
                self.assertEqual(sampler.call_args.args, (engine, [1, 2]))
                self.assertEqual(sampler.call_args.kwargs["max_new_tokens"], 64)
                self.assertIn("42", stdout.getvalue())

    def test_matrix_must_include_every_variant_and_seed(self):
        from benchmark_mac_tuning import validate_trial
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            validate_trial([], "draft")
