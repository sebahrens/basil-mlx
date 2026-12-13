"""Deterministic cached decoding parity for the pinned Basil-1B checkpoint.

Run on Apple Silicon with MLX, Torch and basil_infer installed:
    python test_parity.py
"""
import math
import unittest
from unittest.mock import patch

import mlx.core as mx
import numpy as np
import torch
from safetensors.torch import load_file

from basil_mlx import MLXEngine
from basil_infer.formatting import ChatTokenizer
from basil_infer.model import BasilConfig, BasilInference, BasilModel, X0KVCache


def torch_reference(engine):
    path = engine.checkpoint_path
    cfg = BasilConfig.from_json(path / "config.json")
    tokenizer = ChatTokenizer(path / "tokenizer", cfg.special_tokens)
    with torch.device("meta"):
        model = BasilModel(cfg)
    model.load_state_dict(load_file(str(path / "model.safetensors")), assign=True)
    rotary = model.backbone.rotary_emb
    inv_freq = rotary.inv_freq.float()
    model.to(dtype=torch.bfloat16).eval()
    rotary.inv_freq = inv_freq
    return BasilInference(model, tokenizer, device="cpu")


class CachedBlockParity(unittest.TestCase):
    checkpoint = "base"

    def setUp(self):
        self.engine = MLXEngine(checkpoint=self.checkpoint)
        self.reference = torch_reference(self.engine)
        self.generator = torch.Generator().manual_seed(101)

    def noise(self, rows):
        return torch.randn(
            rows, self.engine.B_sz, self.engine.hidden_size, generator=self.generator
        ).bfloat16()

    def mlx_noise(self, noise):
        value = mx.array(noise.float().numpy()).astype(mx.bfloat16)

        def normal(shape, *, dtype):
            self.assertEqual(tuple(shape), tuple(noise.shape))
            return value.astype(dtype)

        return patch("basil_mlx.mx.random.normal", side_effect=normal)

    def torch_noise(self, noise):
        def randn_like(hidden):
            self.assertEqual(hidden.shape, noise.shape)
            return noise.to(hidden)

        return patch("basil_infer.dit.torch.randn_like", side_effect=randn_like)

    def mlx_forward(self, tokens, index, alpha, latent, noise):
        # Capture the real output projection without duplicating the MLX forward.
        projections = []
        linear = self.engine.linear

        def capture(name, x):
            result = linear(name, x)
            if name == "output":
                projections.append(result.astype(mx.float32))
            return result

        with self.mlx_noise(noise), patch.object(self.engine, "linear", side_effect=capture):
            top, confidence, entropy, next_latent = self.engine.forward_block(
                tokens, index, alpha, latent
            )
        self.assertEqual(len(projections), 1)
        logits = torch.from_numpy(np.array(projections[0]))
        return logits, top, confidence, entropy, next_latent

    def torch_forward(self, tokens, index, alpha, latent, cache, noise):
        # Torch's cache stores a single prefix row. View it across draft rows
        # before concatenation, as MLX does in its attention path.
        expanded = X0KVCache()
        expanded.length = cache.length
        if cache.slots is not None:
            expanded.slots = [
                [tensor.expand(tokens.shape[0], -1, -1, -1) for tensor in pair]
                for pair in cache.slots
            ]
        with self.torch_noise(noise):
            out, next_latent = self.reference.block_hidden(
                tokens, index, alpha, expanded, latent=latent, return_latent=True
            )
        logits = self.reference.logits(out).float()
        logp = torch.log_softmax(logits, dim=-1)
        probs = logp.exp()
        confidence, top = probs.max(dim=-1)
        entropy = -(probs * logp).sum(dim=-1)
        return logits, top, confidence, entropy, next_latent.float()

    def assert_error(self, name, actual, expected, *, max_abs, rms):
        self.assertEqual(actual.shape, expected.shape, name)
        error = (actual - expected).abs()
        worst = error.max().item()
        rmse = error.square().mean().sqrt().item()
        self.assertTrue(math.isfinite(worst) and math.isfinite(rmse), name)
        self.assertLessEqual(rmse, rms, f"{name} RMS error")
        self.assertLessEqual(worst, max_abs, f"{name} maximum absolute error")

    def assert_outputs(self, actual, expected, selected_row):
        logits, _, confidence, entropy, latent = actual
        ref_logits, _, ref_confidence, ref_entropy, ref_latent = expected
        # BF16 reductions across 29 executed layers differ between ATen CPU and
        # Metal. Observed worst RMS errors across the six cases were 0.301
        # (logits), 0.015 (confidence), 0.306 (entropy), and 0.812 (latent).
        # Use both RMS and absolute bounds to detect widespread errors as well
        # as outliers. The raw latent has large channels before the final norm.
        self.assert_error("logits", logits, ref_logits, max_abs=6.5, rms=0.36)
        self.assert_error("confidence", confidence, ref_confidence, max_abs=0.09, rms=0.02)
        self.assert_error("entropy", entropy, ref_entropy, max_abs=2.8, rms=0.36)
        self.assert_error("selected latent", latent[selected_row], ref_latent[selected_row],
                          max_abs=50.0, rms=0.95)

    @torch.inference_mode()
    def test_cached_blocks(self):
        block = self.engine.B_sz
        prefix_tokens = torch.randint(0, self.reference.vocab_size, (1, 3 * block),
                                      generator=self.generator)
        tokens = torch.randint(0, self.reference.vocab_size, (1, block),
                               generator=self.generator).repeat(4, 1)
        for row in range(1, 4):
            # Successive rows commit an additional position, like draft branches.
            tokens[row, :row] = prefix_tokens[0, :row]
        steps = torch.tensor([0.25, 0.28, 0.31, 0.34]).unsqueeze(1)
        alpha = self.reference.noise.alpha_t(steps)

        cache = X0KVCache()
        selected_row = 2
        for prefix in (0, 32, 96):
            while cache.length < prefix:
                target = cache.length + block
                noise = self.noise(1)
                with self.torch_noise(noise):
                    self.reference.extend_x0_cache(prefix_tokens, target, cache)
                with self.mlx_noise(noise):
                    self.assertEqual(self.engine.extend_cache(prefix_tokens, target), 1)
            index = prefix // block
            mlx_latent = torch_latent = None
            for latent_on in (False, True):
                with self.subTest(prefix=prefix, latent=latent_on):
                    noise = self.noise(tokens.shape[0])
                    expected = self.torch_forward(tokens, index, alpha, torch_latent, cache, noise)
                    actual = self.mlx_forward(tokens, index, alpha, mlx_latent, noise)
                    self.assert_outputs(actual, expected, selected_row)
                    mlx_latent = actual[-1][selected_row:selected_row + 1]
                    torch_latent = expected[-1][selected_row:selected_row + 1].bfloat16()

        # Two iterations of the same physical layer have distinct cache slots.
        first, second = (self.engine.schedule.index((2, iteration)) for iteration in (0, 1))
        self.engine.cache[first], self.engine.cache[second] = (
            self.engine.cache[second], self.engine.cache[first]
        )
        corrupt = self.mlx_forward(tokens, index, alpha, None, noise)
        expected = self.torch_forward(tokens, index, alpha, None, cache, noise)
        with self.assertRaisesRegex(AssertionError, "logits RMS error"):
            self.assert_outputs(corrupt, expected, selected_row)


if __name__ == "__main__":
    unittest.main()
