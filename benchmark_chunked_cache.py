"""Verify and benchmark the bounded KV cache against the eager MLX engine."""

import argparse
import json
from statistics import median
from time import perf_counter

import mlx.core as mx
import torch

from basil_mlx import MLXEngine
from chunked_cache import ChunkedEngine
from compare_mlx import compare, smoke_cases


def verify(base, chunked):
    generator = torch.Generator().manual_seed(682)
    vocab = base.inf.vocab_size
    tokens = torch.randint(vocab, (2, 160), generator=generator)
    draft = torch.randint(vocab, (4, 32), generator=generator)
    alpha = torch.tensor([[0.9], [0.8], [0.7], [0.6]])
    max_seq = chunked.max_seq
    chunked.max_seq = 192
    try:
        for row, prefixes in ((0, (0, 32, 96, 160)), (1, (32, 64)), (0, (0, 32, 96, 160))):
            base.reset_cache()
            storage = chunked.cache
            chunked.reset_cache()
            assert chunked.cache is storage
            x0 = tokens[row:row + 1]
            for prefix in prefixes:
                results = []
                for engine in (base, chunked):
                    mx.random.seed(900 + prefix)
                    engine.extend_cache(x0, prefix)
                    results.append(engine.forward_block(draft, prefix // 32, alpha, None))
                for reference, actual in zip(*results):
                    torch.testing.assert_close(actual, reference, atol=0, rtol=0)

                if prefix:
                    checked = [
                        mx.all(a == b[:, :, :prefix])
                        for reference, storage in zip(base.cache, chunked.cache)
                        for a, b in zip(reference, storage)
                    ]
                    mx.eval(checked)
                    assert all(value.item() for value in checked), f"KV mismatch at {prefix}"
            if row == 0:
                # This capped growth leaves 32 unused positions even at the longest prefix.
                assert all(k.shape[2] == 192 for k, _ in chunked.cache)
    finally:
        chunked.max_seq = max_seq
    print("Exact KV and verifier parity, including A/B/A reuse and capped capacity.")


def measure_prefill(engines, lengths, repeats):
    generator = torch.Generator().manual_seed(56)
    x0 = torch.randint(next(iter(engines.values())).inf.vocab_size,
                       (1, max(lengths)), generator=generator)
    for length in lengths:
        rows = {name: [] for name in engines}
        for repeat in range(repeats):
            variants = list(engines.items())
            if repeat % 2:
                variants.reverse()
            for name, engine in variants:
                # Keep weights warm and start each timed trial without retained KV buffers.
                for e in engines.values():
                    e.cache = [None] * len(e.schedule)
                    e.reset_cache()
                mx.random.seed(411)
                mx.synchronize()
                active = mx.get_active_memory()
                mx.reset_peak_memory()
                start = perf_counter()
                engine.extend_cache(x0, length)
                mx.synchronize()
                rows[name].append((perf_counter() - start, mx.get_peak_memory() - active))
        for name, runs in rows.items():
            seconds, peaks = zip(*runs)
            print(json.dumps({
                "variant": name,
                "prefix": length,
                "seconds": seconds,
                "median_seconds": median(seconds),
                "peak_extra_bytes": peaks,
            }), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", help="Optional per-request smoke benchmark JSONL path")
    parser.add_argument("--lengths", nargs="+", type=int, default=[32, 512, 4096])
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    engines = {"base": MLXEngine(), "chunked": ChunkedEngine()}
    verify(engines["base"], engines["chunked"])
    if args.output:
        compare({name: (e, "gated_of") for name, e in engines.items()}, smoke_cases(), args.output)
    measure_prefill(engines, args.lengths, args.repeats)


if __name__ == "__main__":
    main()
