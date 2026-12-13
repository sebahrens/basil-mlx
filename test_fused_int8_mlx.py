"""Metal parity tests for fused INT8 transformer blocks and cached inference."""

import os
import unittest

import mlx.core as mx
import torch

from fused_int8_mlx import FusedInt8Engine, fused_int8_transformer
from packed_mlx import PackedEngine, packed_transformer


@unittest.skipUnless(mx.metal.is_available(), "requires Apple Metal")
class FusedInt8Tests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(mx.set_default_device, mx.default_device())
        mx.set_default_device(mx.gpu)
        mx.random.seed(42)

    def assert_equal(self, actual, expected):
        self.assertEqual(actual.shape, expected.shape)
        self.assertEqual(actual.dtype, expected.dtype)
        self.assertTrue(mx.array_equal(actual, expected).item())

    def test_compiled_block_cache_write_and_read(self):
        width, inner = 2048, 128

        def random(shape):
            return mx.random.normal(shape).astype(mx.bfloat16)

        def pack(shape):
            return mx.quantize(random(shape) * .02, group_size=64, bits=8)

        weights = (
            random((width,)), pack((3 * width, width)), pack((width, width)),
            random((width,)), pack((inner, width)), random((inner,)),
            pack((width, inner)), random((width,)),
        )
        rotary = [random((32, 32)) for _ in range(2)]
        cache = tuple(mx.zeros((1, 32, 0, 64), dtype=mx.bfloat16) for _ in range(2))

        for batch, write in ((1, True), (1, True), (1, False), (2, False)):
            with self.subTest(batch=batch, write=write, past=cache[0].shape[2]):
                x = random((batch, 32, width))
                mods = mx.split(random((batch, 1, 6 * width)) * .02, 6, axis=-1)
                expected = packed_transformer(x, mods, weights, rotary, *cache, 8, write)
                actual = fused_int8_transformer(x, mods, weights, rotary, *cache, write)
                if write:
                    for array, reference in zip(actual, expected, strict=True):
                        self.assert_equal(array, reference)
                    cache = tuple(actual[1:])
                else:
                    self.assert_equal(actual, expected)

    @unittest.skipUnless(os.environ.get("HF_HUB_OFFLINE") == "1", "requires the pinned base snapshot cached")
    def test_base_checkpoint_cached_inference_matches_packed_int8(self):
        fused, packed = FusedInt8Engine(), PackedEngine(8)
        self.assertEqual(fused.checkpoint, packed.checkpoint)
        rng = torch.Generator().manual_seed(101)
        length = 2 * packed.B_sz
        prompt = torch.randint(packed.inf.vocab_size, (1, length), generator=rng)

        for engine in (fused, packed):
            mx.random.seed(42)
            self.assertEqual(engine.extend_cache(prompt, length), 2)

        for actual, expected in zip(fused.cache, packed.cache, strict=True):
            for array, reference in zip(actual, expected, strict=True):
                self.assert_equal(array, reference)

        fused_latent = packed_latent = None
        for width in (1, 2):
            with self.subTest(width=width):
                tokens = torch.randint(packed.inf.vocab_size, (width, packed.B_sz), generator=rng)
                alpha = packed.inf.noise.alpha_t(torch.full((width, 1), 0.5))
                mx.random.seed(43)
                expected = packed.forward_block(tokens, 2, alpha, packed_latent)
                mx.random.seed(43)
                actual = fused.forward_block(tokens, 2, alpha, fused_latent)
                for tensor, reference in zip(actual[:3], expected[:3], strict=True):
                    torch.testing.assert_close(tensor, reference, atol=0, rtol=0)
                self.assert_equal(actual[3], expected[3])
                fused_latent, packed_latent = actual[3][:1], expected[3][:1]

        self.assertEqual(fused.cache_len, length)
        fused.reset_cache()
        self.assertEqual(fused.cache_len, 0)
        self.assertTrue(all(slot is None for slot in fused.cache))


if __name__ == "__main__":
    unittest.main()
