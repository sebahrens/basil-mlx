"""Summarize paired Basil benchmark JSONL with prompt-cluster uncertainty."""

import argparse
from collections import Counter, defaultdict
import json
from random import Random
from statistics import mean, quantiles

from benchmark_quality import EXPANDED_CASES, MAX_NEW_TOKENS, score_answer

BACKENDS = ("mps", "mlx")
SEEDS = (42, 43)
BOOTSTRAP_REPLICATES = 10_000


def validate_pairs(rows):
    cases = {case.prompt: case for case in EXPANDED_CASES}
    by_pair = defaultdict(dict)
    for row in rows:
        case = cases[row["prompt"]]
        if (row["task"], row["input"], row["expected"]) != (case.task, case.input, case.expected):
            raise ValueError(f"Case changed: {case.prompt}")
        if row["max_new_tokens"] != MAX_NEW_TOKENS or row["tokens"] > MAX_NEW_TOKENS:
            raise ValueError(f"Inconsistent token budget for {case.prompt}")
        score = score_answer(row["answer"], case.expected, row["finish_reason"])
        if any(row[key] != value for key, value in score.items()):
            raise ValueError(f"Recorded score disagrees with final-answer scorer for {case.prompt}")
        pair = by_pair[row["prompt"], row["seed"]]
        backend = row["backend"]
        if backend not in BACKENDS or backend in pair:
            raise ValueError(f"Unexpected or duplicate backend {backend!r} for {case.prompt}")
        pair[backend] = row
    if set(by_pair) != {(prompt, seed) for prompt in cases for seed in SEEDS}:
        raise ValueError("Expected both seeds for every expanded case")

    for seed_index, seed in enumerate(SEEDS):
        for case_index, case in enumerate(EXPANDED_CASES):
            pair = by_pair[case.prompt, seed]
            if set(pair) != set(BACKENDS):
                raise ValueError(f"Missing backend for {case.prompt}, seed {seed}")
            reference, comparison = (pair[backend] for backend in BACKENDS)
            for field in ("input_ids", "max_new_tokens", "revision"):
                if reference[field] != comparison[field]:
                    raise ValueError(f"Different {field} for {case.prompt}, seed {seed}")
            expected_order = 1 + (seed_index * len(EXPANDED_CASES) + case_index) % 2
            if (reference["order"], comparison["order"]) != (expected_order, 3 - expected_order):
                raise ValueError(f"Invalid backend order for {case.prompt}, seed {seed}")
    return by_pair


def backend_summary(rows):
    outcomes = Counter(row["correct"] for row in rows)
    latency = [row["seconds"] for row in rows]
    percentiles = quantiles(latency, n=100, method="inclusive")
    return {
        "correct": outcomes[True],
        "completed": len(rows) - outcomes[None],
        "capped": outcomes[None],
        "total": len(rows),
        "accuracy": outcomes[True] / len(rows),
        "completed_accuracy": outcomes[True] / (len(rows) - outcomes[None]) if len(rows) > outcomes[None] else None,
        "latency_seconds": {
            "min": min(latency),
            "p25": percentiles[24],
            "p50": percentiles[49],
            "p75": percentiles[74],
            "p90": percentiles[89],
            "max": max(latency),
        },
    }


def prompt_accuracies(by_pair):
    per_prompt = defaultdict(list)
    for (prompt, _), pair in by_pair.items():
        per_prompt[prompt].append(pair)
    return {
        backend: [mean(pair[backend]["correct"] is True for pair in per_prompt[prompt])
                  for prompt in sorted(per_prompt)]
        for backend in BACKENDS
    }


def bootstrap_interval(values):
    rng = Random(42)
    simulated = [mean(rng.choices(values, k=len(values))) for _ in range(BOOTSTRAP_REPLICATES)]
    quantile_points = quantiles(simulated, n=40, method="inclusive")
    return [quantile_points[0], quantile_points[-1]]


def task_summary(bucket):
    by_backend = prompt_accuracies(bucket)
    deltas = [mlx - mps for mps, mlx in zip(by_backend["mps"], by_backend["mlx"])]
    result = {}
    for backend in BACKENDS:
        result[backend] = backend_summary([pair[backend] for pair in bucket.values()])
        result[backend]["accuracy_bootstrap_95_interval"] = bootstrap_interval(by_backend[backend])
    result["paired_accuracy_delta"] = {
        "unique_prompts": len(deltas),
        "mlx_minus_mps": mean(deltas),
        "bootstrap_95_interval": bootstrap_interval(deltas),
    }
    return result


def summarize(rows):
    pairs = validate_pairs(rows)
    buckets = {"overall": pairs}
    for key, pair in pairs.items():
        task = pair["mps"]["task"]
        buckets.setdefault(task, {})[key] = pair
    return {name: task_summary(bucket) for name, bucket in buckets.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=argparse.FileType("r"))
    args = parser.parse_args()
    with args.path as source:
        print(json.dumps(summarize([json.loads(line) for line in source]), indent=2))


if __name__ == "__main__":
    main()
