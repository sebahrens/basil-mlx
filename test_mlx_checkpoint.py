"""Pinned MLX checkpoint validation. Offline smoke requires both cached snapshots."""

import os
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import torch
from huggingface_hub.errors import LocalEntryNotFoundError

from basil_mlx import CHECKPOINTS, MLXEngine, validate_config, validate_weights
from basil_infer.model import BasilConfig
from compiled_mlx import CompiledEngine
from profile_mlx import ProfiledMLXEngine


class MLXCheckpointTests(unittest.TestCase):
    def test_explicit_errors(self):
        with self.assertRaisesRegex(ValueError, "Unknown MLX checkpoint"):
            MLXEngine(checkpoint="main")
        with (
            patch("basil_mlx.snapshot_download", side_effect=LocalEntryNotFoundError("offline")),
            self.assertRaisesRegex(RuntimeError, f"{CHECKPOINTS['tsd'].repo_id}@{CHECKPOINTS['tsd'].revision}"),
        ):
            MLXEngine(checkpoint="tsd")
        with self.assertRaisesRegex(ValueError, "n_heads"):
            validate_config(replace(BasilConfig(), n_heads=16))
        key = "backbone.output.weight"
        model = SimpleNamespace(state_dict=lambda: {key: torch.empty((8, 4), device="meta")})
        with self.assertRaisesRegex(ValueError, "missing=.*backbone.output.weight"):
            validate_weights({}, model)
        with self.assertRaisesRegex(ValueError, "shape"):
            validate_weights({key: SimpleNamespace(shape=(4, 8))}, model)
        with (
            patch("basil_mlx.snapshot_download", return_value="cached"),
            patch("basil_mlx.BasilConfig.from_json", return_value=BasilConfig()),
            patch("basil_mlx.ChatTokenizer", return_value=SimpleNamespace(vocab_size=65536, ids={})),
            self.assertRaisesRegex(ValueError, "checkpoint tokenizer"),
        ):
            MLXEngine()

    @unittest.skipUnless(os.environ.get("HF_HUB_OFFLINE") == "1", "Requires both pinned snapshots cached")
    def test_offline_load_and_first_prediction(self):
        for choice in CHECKPOINTS:
            with self.subTest(checkpoint=choice):
                engine = MLXEngine() if choice == "base" else MLXEngine(checkpoint=choice)
                self.assertEqual(engine.checkpoint, CHECKPOINTS[choice])
                self.assertEqual(engine.checkpoint_path.name, CHECKPOINTS[choice].revision)
                self.assertEqual(CompiledEngine(engine).checkpoint, engine.checkpoint)
                self.assertEqual(ProfiledMLXEngine(engine).checkpoint, engine.checkpoint)
                tokens = torch.full((1, engine.B_sz), engine.inf.pad_id)
                top, confidence, entropy, latent = engine.forward_block(tokens, 0, torch.ones(1, 1), None)
                self.assertEqual(top.shape, tokens.shape)
                self.assertEqual(latent.shape, (1, engine.B_sz, engine.hidden_size))
                self.assertTrue(torch.isfinite(confidence).all() and torch.isfinite(entropy).all())


if __name__ == "__main__":
    unittest.main()
