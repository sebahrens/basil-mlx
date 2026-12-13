"""Numerical and cached-checkpoint tests for compiled packed MLX blocks."""

import os
import unittest
from unittest.mock import patch

import mlx.core as mx
import torch
from huggingface_hub.errors import LocalEntryNotFoundError

from basil_mlx import CHECKPOINTS, host
from metal_reduction import reduce_logits
from packed_mlx import PackedEngine
from quantized_mlx import QuantizedEngine


class PackedEngineTests(unittest.TestCase):
    def test_invalid_bits_are_rejected_before_loading(self):
        with patch("basil_mlx.snapshot_download") as download:
            for bits in (0, 2, 16):
                with self.subTest(bits=bits), self.assertRaisesRegex(ValueError, "bits must be 4 or 8"):
                    PackedEngine(bits)
        download.assert_not_called()

    def test_explicit_checkpoint_is_forwarded(self):
        spec = CHECKPOINTS["tsd"]
        with (
            patch("basil_mlx.snapshot_download", side_effect=LocalEntryNotFoundError("offline")) as download,
            self.assertRaisesRegex(RuntimeError, spec.revision),
        ):
            PackedEngine(8, checkpoint="tsd")
        self.assertEqual(download.call_args.args, (spec.repo_id,))
        self.assertEqual(download.call_args.kwargs["revision"], spec.revision)


@unittest.skipUnless(os.environ.get("HF_HUB_OFFLINE") == "1", "Requires both pinned snapshots cached")
class PackedInferenceTests(unittest.TestCase):
    def check_weight_ownership(self, engine):
        self.assertEqual(engine.checkpoint, CHECKPOINTS["base"])
        names = {1: "attn_qkv", 2: "attn_out", 4: "mlp.0", 6: "mlp.2"}
        expected = {prefix + name for prefix in engine.block_weights for name in names.values()}
        self.assertEqual(set(engine.packed), expected)
        for prefix, block in engine.block_weights.items():
            for index, name in names.items():
                packed = engine.packed[prefix + name]
                self.assertNotIn(prefix + name + ".weight", engine.w)
                self.assertIs(block[index], packed)
                self.assertEqual(tuple(part.dtype for part in packed), (mx.uint32, mx.bfloat16, mx.bfloat16))
        self.assertEqual(engine.w["tok_embeddings.embedding"].dtype, mx.bfloat16)
        self.assertEqual(engine.w["output.weight"].dtype, mx.bfloat16)

    def check_inference_parity(self, packed, eager):
        generator = torch.Generator().manual_seed(101)
        block = packed.B_sz
        length = 2 * block
        prompt = torch.randint(eager.inf.vocab_size, (1, length), generator=generator)
        mx.random.seed(42)
        self.assertEqual(eager.extend_cache(prompt, length), 2)
        mx.random.seed(42)
        self.assertEqual(packed.extend_cache(prompt, length), 2)

        for actual, expected in zip(packed.cache, eager.cache, strict=True):
            for actual_array, expected_array in zip(actual, expected, strict=True):
                self.assertTrue(mx.array_equal(actual_array, expected_array).item())

        self.assertIs(packed.reduce_logits, reduce_logits)
        packed_latent = eager_latent = None
        for width in (1, 4):
            tokens = torch.randint(eager.inf.vocab_size, (width, block), generator=generator)
            alpha = eager.inf.noise.alpha_t(torch.full((width, 1), 0.5))
            mx.random.seed(43)
            expected = eager.forward_block(tokens, 2, alpha, eager_latent)
            mx.random.seed(43)
            actual = packed.forward_block(tokens, 2, alpha, packed_latent)
            self.assertTrue(torch.equal(actual[0], expected[0]))
            torch.testing.assert_close(actual[1], expected[1], atol=2e-6, rtol=2e-6)
            torch.testing.assert_close(actual[2], expected[2], atol=3e-5, rtol=2e-6)
            self.assertIsInstance(actual[3], mx.array)
            self.assertEqual(actual[3].dtype, mx.bfloat16)
            self.assertTrue(torch.equal(host(actual[3].astype(mx.float32)), expected[3]))
            packed_latent, eager_latent = actual[3][:1], expected[3][:1]

        self.assertEqual(packed.cache_len, length)
        packed.reset_cache()
        self.assertEqual(packed.cache_len, 0)
        self.assertTrue(all(slot is None for slot in packed.cache))

    def test_int4_and_int8_match_eager_quantization(self):
        for bits in (4, 8):
            with self.subTest(bits=bits):
                packed, eager = PackedEngine(bits), QuantizedEngine(bits)
                self.check_weight_ownership(packed)
                self.check_inference_parity(packed, eager)
                del packed, eager

    def test_tsd_checkpoint_smoke(self):
        engine = PackedEngine(4, checkpoint="tsd")
        self.assertEqual(engine.checkpoint, CHECKPOINTS["tsd"])
        self.assertEqual(engine.checkpoint_path.name, engine.checkpoint.revision)
        tokens = torch.full((1, engine.B_sz), engine.inf.pad_id)
        top, confidence, entropy, latent = engine.forward_block(tokens, 0, torch.ones(1, 1), None)
        self.assertEqual(top.shape, tokens.shape)
        self.assertEqual(latent.shape, (1, engine.B_sz, engine.hidden_size))
        self.assertTrue(torch.isfinite(confidence).all() and torch.isfinite(entropy).all())


if __name__ == "__main__":
    unittest.main()
