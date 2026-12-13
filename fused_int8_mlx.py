"""Compiled packed INT8 transformer with fused Metal QKV and AdaLN."""

import mlx.core as mx
import mlx.nn as nn

from fused_mlx import fused_adaln, fused_qkv
from packed_mlx import PackedEngine


@mx.compile
def fused_int8_transformer(x, mods, weights, rotary, cached_k, cached_v, write):
    shift, scale, gate, shift2, scale2, gate2 = mods
    norm1, qkv_weight, output_weight, norm2, up, up_bias, down, down_bias = weights
    batch, length, dim = x.shape

    def project(z, weight):
        return mx.quantized_matmul(z, *weight, group_size=64, bits=8, transpose=True)

    z = fused_adaln(x, norm1, scale, shift)
    q, k, v = fused_qkv(project(z, qkv_weight), rotary, cached_k, cached_v)
    z = mx.fast.scaled_dot_product_attention(q, k, v, scale=0.125)
    z = z.transpose(0, 2, 1, 3).reshape(batch, length, dim)
    z, x = fused_adaln(x, norm2, scale2, shift2, projection=project(z, output_weight), gate=gate)
    z = nn.gelu_approx(project(z, up) + up_bias)
    x = x + gate2 * (project(z, down) + down_bias)
    return (x, k, v) if write else x


class FusedInt8Engine(PackedEngine):
    """Run packed INT8 projections and fused Metal attention preparation and AdaLN."""

    def __init__(self, *, checkpoint="base"):
        super().__init__(8, checkpoint=checkpoint)

    def transform(self, slot, prefix, x, mods, rotate, write):
        cached = self.cache[slot] or self.empty_cache
        result = fused_int8_transformer(x, mods, self.block_weights[prefix], rotate, *cached, write)
        if write:
            x, k, v = result
            self.cache[slot] = (k, v)
            return x
        return result
