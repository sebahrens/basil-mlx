"""Numerical tests for Metal QKV packing and the fused MLX transformer."""

import unittest

import mlx.core as mx

from compiled_mlx import transformer
from fused_mlx import fused_adaln, fused_qkv, fused_transformer


@unittest.skipUnless(mx.metal.is_available(), "requires Apple Metal")
class FusedTransformerTests(unittest.TestCase):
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

    def test_qkv_rotary_and_cache(self):
        for batch, length, past in ((1, 32, 0), (4, 32, 32), (12, 32, 97)):
            with self.subTest(batch=batch, length=length, past=past):
                qkv = self.random((batch, length, 3 * 32 * 64))
                cos, sin = self.random((length, 32)), self.random((length, 32))
                cached = [self.random((1, 32, past, 64)) for _ in range(2)]
                q, k, v = (qkv.reshape(batch, length, 3, 32, 64)[:, :, i].transpose(0, 2, 1, 3)
                           for i in range(3))

                def rotate(x):
                    left, right = mx.split(x, 2, axis=-1)
                    return mx.concatenate([left * cos - right * sin, right * cos + left * sin], axis=-1)

                ref_k = mx.concatenate([mx.broadcast_to(cached[0], (batch, 32, past, 64)), rotate(k)], axis=2)
                ref_v = mx.concatenate([mx.broadcast_to(cached[1], (batch, 32, past, 64)), v], axis=2)
                for actual, expected in zip(fused_qkv(qkv, (cos, sin), *cached), (rotate(q), ref_k, ref_v), strict=True):
                    self.assert_equal(actual, expected)

    def test_adaln_with_strided_modulation_and_residual(self):
        x = self.random((4, 32, 2048))
        projection = self.random(x.shape)
        weight = self.random((2048,))
        shift, scale, gate = mx.split(self.random((4, 1, 3 * 2048)), 3, axis=-1)
        expected = mx.fast.layer_norm(x, weight, None, 1e-5) * (1 + scale) + shift
        self.assert_equal(fused_adaln(x, weight, scale, shift), expected)
        expected_residual = x + gate * projection
        expected = mx.fast.layer_norm(expected_residual, weight, None, 1e-5) * (1 + scale) + shift
        norm, residual = fused_adaln(x, weight, scale, shift, projection=projection, gate=gate)
        self.assert_equal(residual, expected_residual)
        self.assert_equal(norm, expected)

    def test_compiled_layer_read_and_write(self):
        # The small MLP suffices to exercise both residual and modulation paths.
        width, inner = 2048, 128
        shapes = [(width,), (3 * width, width), (width, width), (width,),
                  (inner, width), (inner,), (width, inner), (width,)]
        weights = [self.random(shape) * .02 for shape in shapes]
        for batch, write, past in ((1, True, 0), (4, False, 32)):
            with self.subTest(write=write, past=past):
                x = self.random((batch, 32, width))
                mods = mx.split(self.random((batch, 1, 6 * width)) * .02, 6, axis=-1)
                rotary = [self.random((32, 32)) for _ in range(2)]
                cache = [self.random((1, 32, past, 64)) for _ in range(2)]
                args = x, mods, weights, rotary, *cache, write
                expected = transformer(*args)
                for fuse_adaln in (False, True):
                    with self.subTest(fuse_adaln=fuse_adaln):
                        actual = fused_transformer(*args, fuse_adaln)
                        if write:
                            for left, right in zip(actual, expected, strict=True):
                                self.assert_equal(left, right)
                        else:
                            self.assert_equal(actual, expected)


if __name__ == "__main__":
    unittest.main()
