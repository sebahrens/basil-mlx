"""Compiled MLX inference with weight-only affine INT4 or INT8 transformer blocks."""

import mlx.core as mx
import mlx.nn as nn

from compiled_mlx import CompiledEngine
from metal_reduction import reduce_logits
from quantized_mlx import QuantizedEngine


@mx.compile
def packed_transformer(x, mods, weights, rotary, cached_k, cached_v, bits, write):
    shift, scale, gate, shift2, scale2, gate2 = mods
    norm1, qkv_weight, output_weight, norm2, up, up_bias, down, down_bias = weights
    cos, sin = rotary

    def project(z, weight):
        return mx.quantized_matmul(z, *weight, group_size=64, bits=bits, transpose=True)

    def rotate(t):
        left, right = mx.split(t, 2, axis=-1)
        return mx.concatenate([left * cos - right * sin, right * cos + left * sin], axis=-1)

    batch, length, dim = x.shape
    z = mx.fast.layer_norm(x, norm1, None, 1e-5) * (1 + scale) + shift
    qkv = project(z, qkv_weight).reshape(batch, length, 3, 32, 64)
    q, k, v = [qkv[:, :, j].transpose(0, 2, 1, 3) for j in range(3)]
    q, k = rotate(q), rotate(k)
    if cached_k.shape[2]:
        shape = (batch, *cached_k.shape[1:])
        k = mx.concatenate([mx.broadcast_to(cached_k, shape), k], axis=2)
        v = mx.concatenate([mx.broadcast_to(cached_v, shape), v], axis=2)
    z = mx.fast.scaled_dot_product_attention(q, k, v, scale=0.125)
    z = z.transpose(0, 2, 1, 3).reshape(batch, length, dim)
    x = x + gate * project(z, output_weight)
    z = mx.fast.layer_norm(x, norm2, None, 1e-5) * (1 + scale2) + shift2
    z = nn.gelu_approx(project(z, up) + up_bias)
    x = x + gate2 * (project(z, down) + down_bias)
    return (x, k, v) if write else x


class PackedEngine(QuantizedEngine):
    native_latent = True
    reduce_logits = staticmethod(reduce_logits)
    rotary = CompiledEngine.rotary

    def __init__(self, bits, *, checkpoint="base"):
        super().__init__(bits, checkpoint=checkpoint)
        # The eager quantizer evaluates each packed tuple and drops its BF16
        # matrix. These block tuples reference the arrays it already owns.
        self.block_weights = {}
        for layer in {layer for layer, _ in self.schedule}:
            prefix = f"layers.{layer}."
            self.block_weights[prefix] = (
                self.w[prefix + "norm1.weight"],
                self.packed[prefix + "attn_qkv"],
                self.packed[prefix + "attn_out"],
                self.w[prefix + "norm2.weight"],
                self.packed[prefix + "mlp.0"],
                self.w[prefix + "mlp.0.bias"],
                self.packed[prefix + "mlp.2"],
                self.w[prefix + "mlp.2.bias"],
            )
        empty = mx.zeros((1, 32, 0, 64), dtype=self.w["tok_embeddings.embedding"].dtype)
        self.empty_cache = (empty, empty)

    def transform(self, slot, prefix, x, mods, rotate, write):
        cached = self.cache[slot] or self.empty_cache
        result = packed_transformer(
            x, mods, self.block_weights[prefix], rotate, *cached, self.bits, write
        )
        if write:
            x, k, v = result
            self.cache[slot] = (k, v)
            return x
        return result
