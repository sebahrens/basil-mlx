"""Experimental MLX attention with a single shared copy of the clean prefix."""

import argparse
import json
import sys
from contextlib import nullcontext
from pathlib import Path
from statistics import median
from time import perf_counter

import mlx.core as mx

from basil_mlx import MLXEngine


class SharedPrefixEngine(MLXEngine):
    def reset_cache(self):
        super().reset_cache()
        self._mask_shape = None
        self._mask = None

    def attend(self, slot, q, k, v, write):
        cached = self.cache[slot]
        batch, heads, block, dim = q.shape
        if write or cached is None or batch == 1:
            return super().attend(slot, q, k, v, write)

        prefix_k, prefix_v = cached
        prefix = prefix_k.shape[2]
        shape = (batch, block, prefix)
        if shape != self._mask_shape:
            branches = mx.arange(batch * block) // block
            # Every query sees the shared prefix and its own complete tail block.
            visible = branches[:, None] == branches[None, :]
            self._mask = mx.concatenate([mx.ones((batch * block, prefix), mx.bool_), visible], axis=1)
            self._mask_shape = shape

        # Move the branch axis into sequence length so keys and values need only
        # one copy of the prefix. A single softmax normalizes prefix and tail.
        packed_shape = (1, heads, batch * block, dim)
        q = q.transpose(1, 0, 2, 3).reshape(packed_shape)
        k = k.transpose(1, 0, 2, 3).reshape(packed_shape)
        v = v.transpose(1, 0, 2, 3).reshape(packed_shape)
        attended = mx.fast.scaled_dot_product_attention(
            q, mx.concatenate([prefix_k, k], axis=2), mx.concatenate([prefix_v, v], axis=2),
            scale=0.125, mask=self._mask,
        )
        return attended.reshape(heads, batch, block, dim).transpose(1, 0, 2, 3)


def attention_engines(prefix, slots):
    base = object.__new__(MLXEngine)
    shared = object.__new__(SharedPrefixEngine)
    for engine in (base, shared):
        engine.schedule = [None] * slots
        engine.reset_cache()
    if prefix:
        cached = tuple(
            mx.random.normal((1, 32, prefix, 64), dtype=mx.bfloat16) for _ in range(2)
        )
        mx.eval(cached)
        for engine in (base, shared):
            engine.cache[:] = [cached] * slots
    return base, shared


def benchmark_attention(prefix, width, slots=29, repeats=5):
    base, shared = attention_engines(prefix, slots)
    args = tuple(mx.random.normal((width, 32, 32, 64), dtype=mx.bfloat16) for _ in range(3))
    mx.eval(args)
    expected = base.attend(0, *args, False)
    actual = shared.attend(0, *args, False)
    error = mx.abs(expected.astype(mx.float32) - actual.astype(mx.float32))
    max_error = mx.max(error).item()
    if max_error > 0.0078125:
        raise RuntimeError(f"Attention mismatch at prefix {prefix}, width {width}: {max_error}")
    if prefix and width > 1:
        q, k, v = args
        foreign_k = mx.concatenate([k[:1], k[1:] + 64], axis=0)
        foreign_v = mx.concatenate([v[:1], v[1:] + 64], axis=0)
        changed = shared.attend(0, q, foreign_k, foreign_v, False)
        if not mx.array_equal(actual[0], changed[0]).item():
            raise RuntimeError(f"Verifier rows leak at prefix {prefix}, width {width}")
        del foreign_k, foreign_v, changed
    del expected, actual, error

    def trial(engine):
        mx.synchronize()
        mx.reset_peak_memory()
        active_bytes = mx.get_active_memory()
        start = perf_counter()
        outputs = [engine.attend(slot, *args, False) for slot in range(slots)]
        mx.eval(outputs)
        mx.synchronize()
        return {
            "ms": (perf_counter() - start) * 1000,
            "peak_bytes_over_inputs": mx.get_peak_memory() - active_bytes,
        }

    engines = {"base": base, "shared": shared}
    for engine in engines.values():
        trial(engine)
    samples = {name: [] for name in engines}
    for index in range(repeats):
        order = list(engines) if index % 2 == 0 else list(reversed(engines))
        for name in order:
            samples[name].append(trial(engines[name]))
    return {
        "prefix_tokens": prefix,
        "width": width,
        "attention_calls": slots,
        "repeats": repeats,
        "max_abs_error": max_error,
        "variants": {
            name: {
                "median_ms": median(row["ms"] for row in rows),
                "median_peak_bytes_over_inputs": median(row["peak_bytes_over_inputs"] for row in rows),
            }
            for name, rows in samples.items()
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attention", type=Path, help="JSONL output path for attention timings")
    parser.add_argument("--requests", type=Path, help="JSONL output path for paired generation trials")
    args = parser.parse_args()
    mx.set_default_device(mx.gpu)
    mx.random.seed(42)
    with args.attention.open("w") if args.attention else nullcontext(sys.stdout) as stream:
        for prefix in (0, 32, 512, 4096):
            for width in (1, 4, 12):
                print(json.dumps(benchmark_attention(prefix, width)), file=stream, flush=True)
    if args.requests is not None:
        from compare_mlx import compare, smoke_cases

        base = MLXEngine()
        shared = object.__new__(SharedPrefixEngine)
        shared.__dict__.update(vars(base))
        shared.reset_cache()
        compare(
            {"base": (base, "gated_of"), "shared": (shared, "gated_of")},
            smoke_cases(), args.requests, seeds=(42, 43),
        )


if __name__ == "__main__":
    main()
