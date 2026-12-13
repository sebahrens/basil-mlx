"""Benchmark shape-specialized MLX transformer blocks on the pinned BF16 checkpoint."""

import argparse
import json
import platform
import sys
from contextlib import redirect_stdout
from importlib.metadata import version
from pathlib import Path
from statistics import median
from time import perf_counter

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import torch

from basil_mlx import MLXEngine, REVISION


@mx.compile
def transformer(x, mods, weights, rotary, cached_k, cached_v, write):
    """The layer consumes the current hidden state and the slot's historical K/V."""
    shift, scale, gate, shift2, scale2, gate2 = mods
    norm1, qkv_weight, output_weight, norm2, up, up_bias, down, down_bias = weights
    cos, sin = rotary

    def rotate(t):
        left, right = mx.split(t, 2, axis=-1)
        return mx.concatenate([left * cos - right * sin, right * cos + left * sin], axis=-1)

    batch, length, dim = x.shape
    z = mx.fast.layer_norm(x, norm1, None, 1e-5) * (1 + scale) + shift
    qkv = (z @ qkv_weight.T).reshape(batch, length, 3, 32, 64)
    q, k, v = [qkv[:, :, j].transpose(0, 2, 1, 3) for j in range(3)]
    q, k = rotate(q), rotate(k)
    if cached_k.shape[2]:
        shape = (batch, *cached_k.shape[1:])
        k = mx.concatenate([mx.broadcast_to(cached_k, shape), k], axis=2)
        v = mx.concatenate([mx.broadcast_to(cached_v, shape), v], axis=2)
    z = mx.fast.scaled_dot_product_attention(q, k, v, scale=0.125)
    z = z.transpose(0, 2, 1, 3).reshape(batch, length, dim)
    x = x + gate * (z @ output_weight.T)
    z = mx.fast.layer_norm(x, norm2, None, 1e-5) * (1 + scale2) + shift2
    z = nn.gelu_approx(z @ up.T + up_bias)
    x = x + gate2 * (z @ down.T + down_bias)
    return (x, k, v) if write else x


class CompiledEngine(MLXEngine):
    def __init__(self, eager=None, *, checkpoint=None):
        if eager is None:
            eager = MLXEngine(checkpoint="base" if checkpoint is None else checkpoint)
        elif checkpoint is not None and checkpoint != eager.checkpoint.name:
            raise ValueError("CompiledEngine checkpoint does not match the eager engine")
        # Reuse evaluated weights and prompt tooling. Cache state stays request-local.
        self.__dict__.update(vars(eager))
        self.reset_cache()
        names = (
            "norm1.weight", "attn_qkv.weight", "attn_out.weight", "norm2.weight",
            "mlp.0.weight", "mlp.0.bias", "mlp.2.weight", "mlp.2.bias",
        )
        self.block_weights = {
            prefix: tuple(self.w[prefix + name] for name in names)
            for prefix in {f"layers.{layer}." for layer, _ in self.schedule}
        }
        empty = mx.zeros((1, 32, 0, 64), dtype=self.w["tok_embeddings.embedding"].dtype)
        self.empty_cache = (empty, empty)

    def rotary(self, offset, length, dtype):
        freq = mx.arange(offset, offset + length)[:, None] * self.w["rotary_emb.inv_freq"].astype(mx.float32)
        return mx.cos(freq).astype(dtype), mx.sin(freq).astype(dtype)

    def transform(self, slot, prefix, x, mods, rotate, write):
        # The inherited backbone samples recurrent noise before calling this method.
        # Its effect enters the graph via x, so each call uses the current draw.
        cached = self.cache[slot] or self.empty_cache
        result = transformer(x, mods, self.block_weights[prefix], rotate, *cached, write)
        if write:
            x, k, v = result
            self.cache[slot] = (k, v)
            return x
        return result


def timed(call):
    mx.synchronize()
    start = perf_counter()
    result = call()
    mx.eval(result)
    mx.synchronize()
    return result, (perf_counter() - start) * 1000


def error(actual, expected):
    delta = actual.astype(mx.float32) - expected.astype(mx.float32)
    return {
        "rms": mx.sqrt(mx.mean(mx.square(delta))).item(),
        "max_abs": mx.max(mx.abs(delta)).item(),
    }


def forward(engine, tokens, prefix, sigma, latent=None):
    hidden, next_latent = engine.backbone(tokens, prefix, sigma, latent)
    return engine.linear("output", hidden), next_latent


def seed_forward(engine, seed, tokens, prefix, sigma, latent=None):
    mx.random.seed(seed)
    return forward(engine, tokens, prefix, sigma, latent)


def check_parity(actual, expected):
    logits, latent = (error(a, e) for a, e in zip(actual, expected))
    top_match = mx.mean(mx.argmax(actual[0], axis=-1) == mx.argmax(expected[0], axis=-1)).item()
    if logits["max_abs"] != 0 or latent["max_abs"] != 0:
        raise AssertionError(f"Compiled BF16 outputs differ from eager: {logits=} {latent=}")
    return {"logit_error": logits, "latent_error": latent, "top_token_match": top_match}


def cache_check(compiled, eager):
    errors = [
        error(a, e)
        for actual, expected in zip(compiled.cache, eager.cache, strict=True)
        for a, e in zip(actual, expected, strict=True)
    ]
    worst = {key: max(row[key] for row in errors) for key in errors[0]}
    if worst["max_abs"] != 0:
        raise AssertionError(f"Compiled BF16 cache differs from eager: {worst}")
    return worst


def prefill_step(eager, compiled, prefix_tokens, target):
    mx.random.seed(42)
    _, eager_ms = timed(lambda: eager.extend_cache(prefix_tokens, target))
    mx.random.seed(42)
    _, compiled_ms = timed(lambda: compiled.extend_cache(prefix_tokens, target))
    return {
        "type": "prefill", "prefix_tokens": target - eager.B_sz,
        "eager_ms": eager_ms, "compiled_first_ms": compiled_ms,
        "cache_error": cache_check(compiled, eager),
    }


def verify_shape(eager, compiled, prefix, width, repeats, random):
    tokens = mx.array(random.integers(0, eager.inf.vocab_size, (width, eager.B_sz)))
    sigma = mx.array(np.linspace(0.25, 0.35, width).reshape(-1, 1), dtype=mx.bfloat16)
    mx.eval(tokens, sigma)
    engines = (("eager", eager), ("compiled", compiled))
    first = {}
    for name, engine in engines:
        first[name] = timed(lambda: seed_forward(engine, 42, tokens, prefix, sigma))
    expected, eager_ms = first["eager"]
    actual, compiled_ms = first["compiled"]
    parity = check_parity(actual, expected)
    latent = expected[1][0:1]
    del first, expected, actual
    # Keep clock samples comparable with a materialized selected latent. The
    # compiled transformer sees the same x shape regardless of latent presence.
    samples = {name: [] for name, _ in engines}
    for repeat in range(repeats):
        for name, engine in (engines if repeat % 2 == 0 else engines[::-1]):
            _, elapsed = timed(lambda: seed_forward(engine, 43, tokens, prefix, sigma, latent))
            samples[name].append(elapsed)

    mx.random.seed(42)
    compiled_pair = []
    for _ in range(2):
        result, _ = timed(lambda: forward(compiled, tokens, prefix, sigma, latent))
        compiled_pair.append(result)
    mx.random.seed(42)
    carried = []
    for result in compiled_pair:
        reference, _ = timed(lambda: forward(eager, tokens, prefix, sigma, latent))
        carried.append(check_parity(result, reference))
    fresh_noise = error(compiled_pair[0][1], compiled_pair[1][1])
    if fresh_noise["max_abs"] == 0:
        raise AssertionError("Consecutive unseeded forwards reused recurrent noise")

    return {
        "type": "verify", "prefix_tokens": prefix, "width": width,
        "eager_first_ms": eager_ms, "compiled_first_ms": compiled_ms,
        "warm_ms": samples, "warm_median_ms": {name: median(rows) for name, rows in samples.items()},
        "no_latent_parity": parity, "carried_latent_parity": carried,
        "different_noise_latent_delta": fresh_noise,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--requests", type=Path, help="JSONL output path for paired generation trials")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")

    eager = MLXEngine()
    compiled = CompiledEngine(eager)
    random = np.random.default_rng(42)
    prefixes = (0, 32, 96)
    prefix_tokens = torch.from_numpy(random.integers(0, eager.inf.vocab_size, (1, max(prefixes))))
    print(json.dumps({
        "type": "config", "revision": REVISION, "machine": platform.machine(),
        "macos": platform.mac_ver()[0], "mlx": version("mlx"), "device": mx.device_info()["device_name"],
        "warm_repeats": args.repeats,
    }), flush=True)
    for prefix in prefixes:
        while eager.cache_len < prefix:
            print(json.dumps(prefill_step(eager, compiled, prefix_tokens, eager.cache_len + eager.B_sz)),
                  flush=True)
        for width in eager.buckets:
            row = verify_shape(eager, compiled, prefix, width, args.repeats, random)
            print(json.dumps(row), flush=True)
    if args.requests is not None:
        from compare_mlx import compare, smoke_cases

        with redirect_stdout(sys.stderr):
            compare(
                {"base": (eager, "gated_of"), "compiled": (compiled, "gated_of")},
                smoke_cases(), args.requests, seeds=(42, 43),
            )


if __name__ == "__main__":
    main()
