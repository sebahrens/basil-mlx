"""BF16 parity for deferred MLP residuals across adjacent Metal blocks."""

import unittest

import mlx.core as mx
import mlx.nn as nn

from deep_fused_mlx import (
    apply_mlp_residual, biased_gelu, deep_fused_transformer, gelu_table, mlp_residual_adaln,
)
from fused_mlx import fused_transformer


@unittest.skipUnless(mx.metal.is_available(), "requires Apple Metal")
class DeepFusedTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(mx.set_default_device, mx.default_device())
        mx.set_default_device(mx.gpu)
        mx.random.seed(42)

    def assert_equal(self, actual, expected):
        self.assertEqual(actual.shape, expected.shape)
        self.assertEqual(actual.dtype, expected.dtype)
        self.assertTrue(mx.array_equal(actual, expected).item())

    @staticmethod
    def random(shape):
        return mx.random.normal(shape).astype(mx.bfloat16)

    def test_residual_and_adaln_with_strided_inputs(self):
        x = self.random((4, 2048, 32)).transpose(0, 2, 1)
        projection = self.random((4, 32, 2048))
        bias, weight = (self.random((4096,))[::2] for _ in range(2))
        shift, gate, scale = mx.split(self.random((4, 1, 3 * 2048)), 3, axis=-1)

        norm, residual = mlp_residual_adaln(x, (projection, bias, gate), weight, scale, shift)
        expected = x + gate * (projection + bias)
        self.assert_equal(residual, expected)
        self.assert_equal(norm, mx.fast.layer_norm(expected, weight, None, 1e-5) * (1 + scale) + shift)

    def test_biased_gelu_matches_mlx(self):
        x = self.random((4, 32, 8192)) * 6
        bias = self.random((8192,)) * .2
        self.assert_equal(biased_gelu(x, bias, gelu_table()), nn.gelu_approx(x + bias))

    def test_adjacent_blocks_and_cache(self):
        width, inner = 2048, 128
        shapes = [(width,), (3 * width, width), (width, width), (width,),
                  (inner, width), (inner,), (width, inner), (width,)]
        weights = [[self.random(shape) * .02 for shape in shapes] for _ in range(2)]
        rotary = [self.random((32, 32)) for _ in range(2)]
        table = gelu_table()
        for batch, write, past in ((1, True, 0), (4, False, 64)):
            with self.subTest(batch=batch, write=write, past=past):
                x = self.random((batch, 32, width))
                mods = [mx.split(self.random((batch, 1, 6 * width)) * .02, 6, axis=-1)
                        for _ in weights]
                cache = [self.random((1, 32, past, 64)) for _ in range(2)]
                expected = x
                pending = ()
                for m, w in zip(mods, weights, strict=True):
                    result = fused_transformer(expected, m, w, rotary, *cache, write, True)
                    actual = deep_fused_transformer(x, pending, m, w, rotary, *cache, table, write)
                    if write:
                        expected, k, v = result
                        x, pending, actual_k, actual_v = actual
                        self.assert_equal(actual_k, k)
                        self.assert_equal(actual_v, v)
                    else:
                        expected = result
                        x, pending = actual
                self.assert_equal(apply_mlp_residual(x, *pending), expected)


if __name__ == "__main__":
    unittest.main()
