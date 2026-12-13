"""Exercise narrow drafts and free commits through the MLX CLI and gated sampler."""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from basil_infer import samplers
from basil_mlx import configure_gated, decode, main
from test_sampler_continuation import TestEngine


class AgreeingEngine(TestEngine):
    B_sz = 8
    buckets = (1, 4, 8, 12)

    def __init__(self):
        super().__init__()
        self.inf.decode = lambda ids, **options: str(ids)
        self.verifier_widths = []

    def forward_block(self, tokens, block, alpha, latent):
        if latent is not None:
            self.verifier_widths.append(tokens.shape[0])
        scores = torch.ones_like(tokens, dtype=torch.float32)
        return torch.full_like(tokens, 2), scores, scores, scores.unsqueeze(-1)


class NarrowDraftTests(unittest.TestCase):
    def test_cli_sets_narrow_width_and_uses_standard_dispatch(self):
        for cap in (None, 1, 2):
            with self.subTest(cap=cap), patch("basil_mlx.make_engine") as load, \
                    patch("basil_mlx.generate") as generate, redirect_stdout(StringIO()):
                engine = AgreeingEngine()
                load.return_value = engine
                generate.return_value = "answer", SimpleNamespace(tokens=1, elapsed_s=0.1)
                flags = [] if cap is None else ["--draft-cap", str(cap)]
                main(["question", *flags])

                self.assertEqual(engine.buckets, (1, 4, 8, 12) if cap is None else (cap + 1,))
                load.assert_called_once_with("baseline", checkpoint="base")
                generate.assert_called_once_with(engine, "question", mode="gated_of",
                                                 think=False, max_new_tokens=64)
                self.assertFalse(hasattr(engine, "gated_decoder"))

    def test_narrow_widths_limit_verifier_in_gated_sampler(self):
        for cap in (1, 2):
            with self.subTest(cap=cap):
                engine = AgreeingEngine()
                configure_gated(engine, draft_cap=cap)
                text, stats = decode(engine, [3], mode="gated_of", think=False, max_new_tokens=9)

                self.assertEqual(text, str([2] * 9))
                self.assertEqual(stats.finish_reason, "length")
                self.assertEqual(stats.total_accepted, 9)
                self.assertEqual(max(engine.verifier_widths), cap + 1)
                self.assertEqual(engine.verifier_widths[-1], 1)
                self.assertEqual(stats.total_tree_nodes, sum(engine.verifier_widths))

    def test_free_tuning_overrides_preset_only_on_configured_engine(self):
        preset = dict(samplers.DECODE_PRESETS["gated_of"][1])
        first_engine, second_engine = AgreeingEngine(), AgreeingEngine()
        for engine in (first_engine, second_engine):
            engine.inf.build_prompt = lambda prompt, budget, think: [3]
        with patch("basil_mlx.make_engine", side_effect=[first_engine, second_engine]), \
                patch("basil_infer.samplers.generate_gated_orderfree", autospec=True) as sampler, \
                redirect_stdout(StringIO()):
            sampler.return_value = [2], SimpleNamespace(tokens=1, elapsed_s=0.1)
            main(["question", "--engine", "fast", "--draft-cap", "1", "--free-threshold", "0.3",
                  "--max-free", "12"])
            main(["question", "--engine", "fast"])

        tuned, default = sampler.call_args_list
        self.assertEqual(tuned.args, (first_engine, [3]))
        self.assertEqual(first_engine.buckets, (2,))
        self.assertEqual(tuned.kwargs, preset | dict(max_new_tokens=64, tau_free=0.3,
                                                     gamma_free=0.3, max_free=12))
        self.assertEqual(default.args, (second_engine, [3]))
        self.assertEqual(default.kwargs, preset | dict(max_new_tokens=64))
        self.assertEqual(samplers.DECODE_PRESETS["gated_of"][1], preset)

    def test_free_commit_limit_is_used_by_gated_sampler(self):
        for max_free in (1, 3):
            with self.subTest(max_free=max_free):
                engine = AgreeingEngine()
                configure_gated(engine, draft_cap=1, free_threshold=2.0, max_free=max_free)
                text, stats = decode(engine, [3], mode="gated_of", think=False, max_new_tokens=9)

                self.assertEqual(text, str([2] * 9))
                self.assertEqual(stats.total_accepted, 9)
                self.assertEqual(stats.total_free_commits, 0 if max_free == 1 else 5)

    def test_coreml_rejects_prompt_overflow(self):
        with patch("basil_mlx.make_engine") as load, redirect_stderr(StringIO()):
            engine = load.return_value
            engine.max_seq = 288
            engine.inf.tokenizer.generation_prompt.return_value = [1] * 256
            with self.assertRaises(SystemExit) as result:
                main(["question", "--engine", "coreml", "--max-new-tokens", "33"])
            self.assertEqual(result.exception.code, 2)

    def test_invalid_options_fail_before_loading(self):
        invalid_flags = (
            ["--engine", "ane-draft", "--mode", "lossless"],
            ["--engine", "ane-draft", "--free-threshold", "1"],
            ["--engine", "coreml", "--mode", "prefix_eb"],
            ["--engine", "ane-prefill", "--device-sampler"],
            ["--draft-cap", "0"],
            ["--draft-cap", "4"],
            ["--draft-cap", "12"],
            ["--draft-cap", "1", "--mode", "lossless"],
            ["--free-threshold", "0.3"],
            ["--engine", "fast", "--mode", "prefix_eb", "--max-free", "8"],
            ["--engine", "hybrid", "--max-free", "8"],
            ["--engine", "fast", "--adaptive-draft", "--max-free", "8"],
            ["--engine", "fast", "--device-sampler", "--free-threshold", "0.5"],
            *(
                ["--engine", "fast", "--free-threshold", value]
                for value in ("nan", "inf", "-0.1", "2.01")
            ),
            *(
                ["--engine", "fast", "--max-free", value]
                for value in ("0", "33", "1.5")
            ),
        )
        for flags in invalid_flags:
            with self.subTest(flags=flags), patch("basil_mlx.make_engine") as load, redirect_stderr(StringIO()):
                with self.assertRaises(SystemExit) as result:
                    main(["question", *flags])
                self.assertEqual(result.exception.code, 2)
                load.assert_not_called()

    def test_free_tuning_accepts_range_bounds(self):
        for threshold, limit in ((0.0, 1), (2.0, 32)):
            with self.subTest(threshold=threshold, limit=limit):
                engine = AgreeingEngine()
                configure_gated(engine, free_threshold=threshold, max_free=limit)
                self.assertEqual(engine.gated_decoder.keywords,
                                 dict(tau_free=threshold, gamma_free=threshold, max_free=limit))
