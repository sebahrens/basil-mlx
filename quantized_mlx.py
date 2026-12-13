"""Weight-only MLX quantization for the large attention and feed-forward matrices."""
from time import perf_counter

import mlx.core as mx

from basil_mlx import MLXEngine


class QuantizedEngine(MLXEngine):
    def __init__(self, bits, *, checkpoint="base"):
        if bits not in (4, 8):
            raise ValueError("bits must be 4 or 8")
        super().__init__(checkpoint=checkpoint)
        start = perf_counter()
        self.bits = bits
        self.packed = {}
        for key in list(self.w):
            if key.startswith("layers.") and key.endswith((
                ".attn_qkv.weight", ".attn_out.weight", ".mlp.0.weight", ".mlp.2.weight"
            )):
                weight = self.w.pop(key)
                packed = mx.quantize(weight, group_size=64, bits=bits)
                mx.eval(packed)
                self.packed[key.removesuffix(".weight")] = packed
        self.pack_seconds = perf_counter() - start

    def linear(self, name, x):
        if name not in self.packed:
            return super().linear(name, x)
        out = mx.quantized_matmul(x, *self.packed[name], group_size=64,
                                  bits=self.bits, transpose=True)
        bias = self.w.get(name + ".bias")
        return out if bias is None else out + bias
