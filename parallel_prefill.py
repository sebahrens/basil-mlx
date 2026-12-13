"""Measure layer-parallel block-masked prefill for Basil-1B."""

import argparse
import json
from contextlib import contextmanager
from importlib.metadata import version
from statistics import median
from time import perf_counter
from unittest.mock import patch

import mlx.core as mx
import torch

from basil_mlx import MLXEngine, REVISION
from benchmark_quality import Case, MAX_NEW_TOKENS
from compare_mlx import compare


class ParallelPrefillEngine(MLXEngine):
    chunk_tokens = 256
    mask_bytes = 1 << 20
    min_parallel_tokens = 0

    def reset_cache(self):
        super().reset_cache()
        self._prefill_mask = None

    def _make_mask(self, start, end):
        # Every query sees the whole block it belongs to and all earlier blocks.
        query_blocks = mx.arange(start, end) // self.B_sz
        key_blocks = mx.arange(end) // self.B_sz
        return key_blocks[None, :] <= query_blocks[:, None]

    def attend(self, slot, q, k, v, write):
        mask = self._prefill_mask
        if mask is None or not write:
            return super().attend(slot, q, k, v, write)
        if self.cache[slot] is not None:
            pk, pv = self.cache[slot]
            k = mx.concatenate([pk, k], axis=2)
            v = mx.concatenate([pv, v], axis=2)
        self.cache[slot] = (k, v)
        return mx.fast.scaled_dot_product_attention(q, k, v, scale=0.125, mask=mask)

    def extend_cache(self, x0, target_len):
        if target_len <= self.cache_len:
            return 0
        if target_len % self.B_sz or target_len > min(self.max_seq, x0.shape[1]):
            raise ValueError("prefill target must be a complete block within the input and context")
        if target_len - self.cache_len < self.min_parallel_tokens:
            return super().extend_cache(x0, target_len)
        # The Boolean mask is shared across layers and carries no batch or head
        # dimensions. A one-block chunk can use ordinary unmasked attention.
        blocks = min(self.chunk_tokens, self.mask_bytes // target_len) // self.B_sz
        chunk = max(1, blocks) * self.B_sz
        passes = 0
        while self.cache_len < target_len:
            start = self.cache_len
            end = min(start + chunk, target_len)
            if end - start == self.B_sz:
                passes += super().extend_cache(x0, end)
                continue
            tokens = mx.array(x0[:, start:end].numpy())
            self._prefill_mask = self._make_mask(start, end)
            previous = self.cache
            self.cache = previous.copy()
            try:
                self.backbone(tokens, start, mx.zeros((1, 1)), write=True)
                mx.eval(self.cache)
            except Exception:
                self.cache = previous
                raise
            finally:
                self._prefill_mask = None
            self.cache_len = end
            passes += 1
        return passes


@contextmanager
def fixed_noise(noise):
    """Slice tokens from one prepared draw regardless of the engine's chunking."""
    offset = 0

    def normal(shape, *, dtype):
        nonlocal offset
        length = shape[1]
        draw = noise[:, offset:offset + length]
        if draw.shape != tuple(shape):
            raise AssertionError(f"unexpected recurrent noise shape {shape}")
        offset += length
        return draw.astype(dtype)

    with patch("basil_mlx.mx.random.normal", side_effect=normal):
        yield
    if offset != noise.shape[1]:
        raise AssertionError(f"consumed {offset} of {noise.shape[1]} recurrent noise positions")


def error_metrics(left, right):
    error = left.astype(mx.float32) - right.astype(mx.float32)
    return mx.max(mx.abs(error)), mx.mean(mx.square(error))


def compare_cache(left, right):
    # Evaluate one cache slot at a time to bound diagnostic memory.
    peaks, squares = [[], []], [[], []]
    for pair_a, pair_b in zip(left, right, strict=True):
        for i, (a, b) in enumerate(zip(pair_a, pair_b, strict=True)):
            if a.shape != b.shape:
                raise AssertionError(f"cache shape mismatch {a.shape} vs {b.shape}")
            peak, square = error_metrics(a, b)
            mx.eval(peak, square)
            peaks[i].append(peak.item())
            squares[i].append(square.item())
    return {
        name: dict(max_abs=max(peaks[i]), rms=(sum(squares[i]) / len(squares[i])) ** 0.5)
        for i, name in enumerate(("key", "value"))
    }


def check_future_leakage(engine, prefix):
    length = 4 * engine.B_sz
    changed = prefix[:, :length].clone()
    mutable = slice(3 * engine.B_sz, None)
    changed[:, mutable] = (changed[:, mutable] + 1) % engine.inf.vocab_size
    noise = mx.random.normal((1, length, engine.hidden_size), dtype=mx.bfloat16)
    mx.eval(noise)
    caches = []
    for tokens in (prefix[:, :length], changed):
        engine.reset_cache()
        with fixed_noise(noise):
            engine.extend_cache(tokens, engine.B_sz)
            if engine.extend_cache(tokens, length) != 1:
                raise AssertionError("leakage test must use a single masked chunk")
        caches.append(engine.cache)
    keep = slice(None, 3 * engine.B_sz)
    earlier = [[tuple(t[:, :, keep] for t in pair) for pair in cache] for cache in caches]
    metrics = compare_cache(*earlier)
    if any(value["max_abs"] != 0 for value in metrics.values()):
        raise AssertionError(f"future tokens changed earlier cache slots: {metrics}")
    engine.reset_cache()
    return metrics


def first_prediction(engine, tokens, length, alpha):
    logits = []

    def capture(values):
        logits.append(values)
        return reduce_logits(values)

    reduce_logits = engine.reduce_logits
    with patch.object(engine, "reduce_logits", side_effect=capture):
        result = engine.forward_block(
            tokens[:, length:length + engine.B_sz], length // engine.B_sz, alpha, None
        )
    return result, logits[0]


def assert_parity(parity, length, block_size):
    # BF16 kernels use different reduction orders when their query shape changes.
    # K/V peaks come from a small number of large channels, so check RMS too.
    limits = {
        "key": (6.0, 0.030),
        "value": (6.0, 0.030),
        "logits": (0.35, 0.065),
        "confidence": (0.001, 0.0003),
        "entropy": (0.080, 0.025),
        "latent": (8.0, 0.110),
    }
    if length == block_size:
        limits = dict.fromkeys(limits, (0.0, 0.0))
    for name, (max_abs, rms) in limits.items():
        error = parity[name]
        if not (error["max_abs"] <= max_abs and error["rms"] <= rms):
            raise AssertionError(f"{length} tokens: {name} exceeded parity bounds: {error}")
    if parity["top1_matches"] < block_size - (0 if length == block_size else 2):
        raise AssertionError(f"{length} tokens: top-1 predictions lost parity")


def benchmark(base, parallel, output, repeats):
    engines = {"base": base, "prefill": parallel}
    generator = torch.Generator().manual_seed(101)
    tokens = torch.randint(base.inf.vocab_size, (1, 4096 + base.B_sz), generator=generator)
    alpha = base.inf.noise.alpha_t(torch.ones(1, 1))
    mx.random.seed(101)
    noise = mx.random.normal((1, tokens.shape[1], base.hidden_size), dtype=mx.bfloat16)
    mx.eval(noise)
    with open(output, "w") as stream:
        def record(row):
            print(json.dumps(dict(revision=REVISION, mlx=version("mlx"), **row)), file=stream, flush=True)

        record(dict(test="future_leakage", **check_future_leakage(parallel, tokens)))
        for engine in engines.values():
            engine.extend_cache(tokens, 64)
            engine.reset_cache()

        for length in (32, 512, 4096):
            timings = {name: [] for name in engines}
            for trial in range(repeats):
                order = tuple(engines)
                for name in order if trial % 2 == 0 else reversed(order):
                    engine = engines[name]
                    engine.reset_cache()
                    mx.synchronize()
                    mx.reset_peak_memory()
                    active = mx.get_active_memory()
                    eval_length = length + base.B_sz if trial == 0 else length
                    with fixed_noise(noise[:, :eval_length]):
                        start = perf_counter()
                        passes = engine.extend_cache(tokens, length)
                        mx.synchronize()
                        elapsed = perf_counter() - start
                        peak = mx.get_peak_memory() - active
                        if trial == 0:
                            prediction, logits = first_prediction(engine, tokens, length, alpha)
                            if name == "base":
                                expected, expected_logits = prediction, logits
                            else:
                                parity = compare_cache(base.cache, engine.cache)
                                parity["top1_matches"] = int((prediction[0] == expected[0]).sum())
                                peak_logits, square_logits = error_metrics(logits, expected_logits)
                                parity["logits"] = dict(max_abs=peak_logits.item(),
                                                        rms=square_logits.item() ** 0.5)
                                for key, actual, ref in zip(
                                    ("confidence", "entropy", "latent"), prediction[1:], expected[1:]
                                ):
                                    delta = actual - ref
                                    parity[key] = dict(max_abs=delta.abs().max().item(),
                                                       rms=delta.square().mean().sqrt().item())
                                record(dict(test="matched_noise", tokens=length, **parity))
                                assert_parity(parity, length, base.B_sz)
                                print(length, parity, flush=True)
                    timings[name].append(elapsed)
                    record(dict(test="prefill", variant=name, tokens=length, trial=trial,
                                seconds=elapsed, passes=passes, peak_bytes_above_idle=peak))
                for engine in engines.values():
                    engine.reset_cache()
            print(length, {name: median(values) for name, values in timings.items()}, flush=True)


def quality_cases(engine):
    # Distinct lookup tasks with an early answer and unrelated trailing records.
    filler = "The depot logs weather observations each morning. " * 48
    cases = []
    for label, value in (("seal number", 42), ("shelf number", 17), ("crate count", 28)):
        prompt = f"The depot's {label} is {value}.\n{filler}\nWhat is the depot's {label}?"
        case = Case("reasoning", prompt, str(value))
        if len(engine.inf.build_prompt(case.input, MAX_NEW_TOKENS, think=False)) < 256:
            raise AssertionError("quality prompt must exercise masked prefill")
        cases.append(case)
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="parallel_prefill_results.jsonl")
    parser.add_argument("--quality-output", default="parallel_prefill_quality.jsonl")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--skip-quality", action="store_true")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    base, parallel = MLXEngine(), ParallelPrefillEngine()
    benchmark(base, parallel, args.output, args.repeats)
    if not args.skip_quality:
        compare({"base": (base, "gated_of"), "prefill": (parallel, "gated_of")},
                quality_cases(base), args.quality_output)


if __name__ == "__main__":
    main()
