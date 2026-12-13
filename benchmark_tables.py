"""Compare native rotary embeddings and precomputed diffusion conditioning."""
from pathlib import Path
from time import perf_counter

import mlx.core as mx
import torch

from basil_mlx import MLXEngine
from compare_mlx import compare, smoke_cases


class NativeRotary(MLXEngine):
    def rotary(self, offset, length, dtype):
        frequencies = 1 / self.w["rotary_emb.inv_freq"].astype(mx.float32)
        return lambda x: mx.fast.rope(x, 64, traditional=False, base=None, scale=1,
                                      offset=offset, freqs=frequencies)


class ScheduleTable(MLXEngine):
    """Only for decoders using the pinned 32-step schedule plus clean prefill."""
    def __init__(self, *, checkpoint="base"):
        super().__init__(checkpoint=checkpoint)
        alpha = self.inf.noise.alpha_t(torch.linspace(1, 0, self.B_sz + 1))
        self.sigmas = -mx.log(mx.array(alpha.numpy())).astype(mx.bfloat16)
        mx.synchronize()
        start = perf_counter()
        c = super().conditioning(self.sigmas[:, None], mx.bfloat16)
        prefixes = [f"layers.{i}." for i in range(self.inf.args.n_layers)] + ["norm."]
        self.table = {p: self.linear(p + "adaLN_modulation", c) for p in prefixes}
        mx.eval(self.table)
        self.build_seconds = perf_counter() - start

    def conditioning(self, sigma, dtype):
        # Sigma is rounded to BF16. Recover the nearest discrete diffusion index.
        alpha = mx.exp(-sigma.astype(mx.float32))
        eps = self.inf.args.noise_eps
        return mx.round((alpha - eps) * self.B_sz / (1 - eps)).astype(mx.int32).reshape(-1)

    def modulation(self, prefix, conditioning, chunks):
        return mx.split(self.table[prefix][conditioning], chunks, axis=-1)


def validate(base, table, native):
    indices = table.conditioning(table.sigmas[:, None], mx.bfloat16)
    assert indices.tolist() == list(range(33))
    errors = []
    for step in range(33):
        c = base.conditioning(table.sigmas[step:step + 1, None], mx.bfloat16)
        for prefix, values in table.table.items():
            ref = base.linear(prefix + "adaLN_modulation", c)
            errors.append(mx.max(mx.abs(ref - values[step:step + 1])))
    peak = mx.max(mx.stack(errors)).item()
    print("table build seconds, bytes, max error", table.build_seconds,
          sum(v.nbytes for v in table.table.values()), peak)
    assert peak < 0.1
    for offset in (0, 32, 4096, 16352):
        x = mx.random.normal((2, 32, 32, 64), dtype=mx.bfloat16)
        ref = base.rotary(offset, 32, x.dtype)(x)
        actual = native.rotary(offset, 32, x.dtype)(x)
        rms = mx.sqrt(mx.mean(mx.square((ref - actual).astype(mx.float32)))).item()
        print("rotary offset, RMS", offset, rms)
        assert rms < 0.01


if __name__ == "__main__":
    base, table, native = MLXEngine(), ScheduleTable(), NativeRotary()
    validate(base, table, native)
    compare({name: (engine, "gated_of") for name, engine in
             [("base", base), ("table", table), ("rope", native)]},
            smoke_cases(), Path(__file__).with_suffix(".jsonl"), seeds=(42, 43))
