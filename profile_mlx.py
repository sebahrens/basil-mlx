"""Profile gated order-free decoding on the pinned BF16 MLX checkpoint."""

import argparse
import json
import platform
from collections import defaultdict
from dataclasses import replace
from importlib.metadata import version
from statistics import median
from time import perf_counter

import mlx.core as mx
import torch

from basil_infer.samplers import DECODE_PRESETS, generate_gated_orderfree
from basil_mlx import MLXEngine, REVISION


class ProfiledMLXEngine(MLXEngine):
    """Collect synchronized timings without changing the engine or sampler."""

    def __init__(self, engine=None, *, checkpoint=None):
        if engine is None:
            engine = MLXEngine(checkpoint="base" if checkpoint is None else checkpoint)
        elif checkpoint is not None and checkpoint != engine.checkpoint.name:
            raise ValueError("ProfiledMLXEngine checkpoint does not match the source engine")
        # Share evaluated weights and tokenizer. Each request resets its own cache.
        self.__dict__.update(vars(engine))
        self.reset_cache()
        self.forwards = []
        self.extensions = []

    def forward_block(self, tokens, index, alpha, latent):
        mx.synchronize()
        start = perf_counter()
        result = super().forward_block(tokens, index, alpha, latent)
        mx.synchronize()
        self.forwards.append({
            "prefix_tokens": self.cache_len,
            "rows": tokens.shape[0],
            "kind": "initial" if latent is None else "verifier",
            "ms": (perf_counter() - start) * 1000,
        })
        return result

    def extend_cache(self, x0, target_len):
        before = self.cache_len
        mx.synchronize()
        start = perf_counter()
        blocks = super().extend_cache(x0, target_len)
        mx.synchronize()
        self.extensions.append({
            "prefix_before": before,
            "prefix_after": self.cache_len,
            "tokens": self.cache_len - before,
            "blocks": blocks,
            "ms": (perf_counter() - start) * 1000,
        })
        return blocks


def make_prompt(engine, prefix_tokens, max_new_tokens):
    question = "What is 17 times 23? Give only the final number."
    prompt = engine.inf.build_prompt(question, max_new_tokens, think=False)
    extra = prefix_tokens - len(prompt)
    if extra < 0:
        raise ValueError(f"prompt needs at least {len(prompt)} prefix tokens")
    # Insert non-special context tokens inside the user turn to keep its framing.
    tokenizer = engine.inf.tokenizer
    filler = tokenizer.encode_text("Context for the arithmetic question. ")
    insertion = prompt.index(tokenizer.ids["im_start"]) + 1 + len(tokenizer.encode_text("user\n"))
    context = (filler * ((extra + len(filler) - 1) // len(filler)))[:extra]
    return prompt[:insertion] + context + prompt[insertion:]


def timed_request(engine, prompt, max_new_tokens, options, seed, *, profile=False):
    engine.reset_cache()
    torch.manual_seed(seed)
    mx.random.seed(seed)
    mx.synchronize()
    if profile:
        mx.reset_peak_memory()
    start = perf_counter()
    output, stats = generate_gated_orderfree(
        engine, prompt, max_new_tokens=max_new_tokens, **options,
    )
    mx.synchronize()
    elapsed_ms = (perf_counter() - start) * 1000
    return output, stats, elapsed_ms


def profile_case(engine, prompt, max_new_tokens, draft_cap, repeats, seed):
    _, preset = DECODE_PRESETS["gated_of"]
    options = {**preset, "k_min": draft_cap, "k_max": draft_cap}
    timed_request(engine, prompt, max_new_tokens, options, seed)
    warm = [
        timed_request(engine, prompt, max_new_tokens, options, seed)
        for _ in range(repeats)
    ]

    engine.reset_cache()
    profiled = ProfiledMLXEngine(engine)
    output, stats, elapsed_ms = timed_request(
        profiled, prompt, max_new_tokens, options, seed, profile=True,
    )
    peak_bytes = mx.get_peak_memory()
    verifier = [event for event in profiled.forwards if event["kind"] == "verifier"]
    extensions = profiled.extensions
    verifier_rows = sum(event["rows"] for event in verifier)
    if verifier_rows != stats.total_tree_nodes:
        raise RuntimeError("recorded verifier rows disagree with sampler node count")
    if len(profiled.forwards) + sum(event["blocks"] for event in extensions) != stats.forward_passes:
        raise RuntimeError("recorded forwards disagree with sampler pass count")
    if any(
        tokens != output or replace(run_stats, elapsed_s=stats.elapsed_s) != stats
        for tokens, run_stats, _ in warm
    ):
        raise RuntimeError("profiled and uninstrumented requests differ")

    grouped = defaultdict(list)
    for event in verifier:
        grouped[event["prefix_tokens"], event["rows"]].append(event["ms"])
    warm_times = [elapsed for _, _, elapsed in warm]
    return {
        "type": "case",
        "prefix_tokens": len(prompt),
        "draft_cap": draft_cap,
        "generated_tokens": len(output),
        "forward_passes": stats.forward_passes,
        "verifier_rows": verifier_rows,
        "drafted_tokens": stats.total_draft_k,
        "accepted_tokens": stats.total_accepted,
        # Each iteration commits at least one token before checking its draft.
        "accepted_draft_tokens": stats.total_accepted - stats.verify_iters - stats.total_free_commits,
        "initial_forward_ms": sum(
            event["ms"] for event in profiled.forwards if event["kind"] == "initial"
        ),
        "verifier_ms": sum(event["ms"] for event in verifier),
        "verifier_by_prefix_and_rows": [
            {"prefix_tokens": prefix, "rows": rows, "calls": len(times), "median_ms": median(times)}
            for (prefix, rows), times in sorted(grouped.items())
        ],
        "cache_extensions": extensions,
        "profiled_request_ms": elapsed_ms,
        "profiled_peak_mlx_bytes": peak_bytes,
        "uninstrumented_warm_ms": warm_times,
        "uninstrumented_warm_median_ms": median(warm_times),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefix-tokens", nargs="+", type=int, default=[32, 512])
    parser.add_argument("--draft-caps", nargs="+", type=int, default=[3, 5, 7, 11])
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.repeats < 1 or args.max_new_tokens < 1:
        parser.error("--repeats and --max-new-tokens must be positive")

    engine = MLXEngine()
    if any(not 1 <= cap < max(engine.buckets) for cap in args.draft_caps):
        parser.error(f"draft caps must be between 1 and {max(engine.buckets) - 1}")
    if any(
        prefix < engine.B_sz or prefix % engine.B_sz or prefix + args.max_new_tokens > engine.max_seq
        for prefix in args.prefix_tokens
    ):
        parser.error("prefixes must be positive whole blocks with room for generation")
    print(json.dumps({
        "type": "config",
        "revision": REVISION,
        "machine": platform.machine(),
        "macos": platform.mac_ver()[0],
        "mlx": version("mlx"),
        "seed": args.seed,
        "max_new_tokens": args.max_new_tokens,
        "warm_repeats": args.repeats,
    }), flush=True)
    for prefix in args.prefix_tokens:
        prompt = make_prompt(engine, prefix, args.max_new_tokens)
        for draft_cap in args.draft_caps:
            print(json.dumps(profile_case(
                engine, prompt, args.max_new_tokens, draft_cap, args.repeats, args.seed,
            )), flush=True)


if __name__ == "__main__":
    main()
