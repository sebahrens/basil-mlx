"""Compare the base checkpoint's three speculative presets on Apple Silicon."""

import argparse

import json
from collections import Counter
from math import isfinite
from statistics import median

from benchmark_quality import EXPANDED_CASES, MAX_NEW_TOKENS, score_answer

PRESETS = ("gated_of", "prefix_eb", "lossless")


def validate(path):
    results = {preset: [] for preset in PRESETS}
    with open(path) as source:
        rows = [json.loads(line) for line in source]
    if len(rows) != len(EXPANDED_CASES) * len(PRESETS):
        raise ValueError("Expected one result per expanded case and preset")

    for index, case in enumerate(EXPANDED_CASES):
        start = index * len(PRESETS)
        first = index % len(PRESETS)
        order = PRESETS[first:] + PRESETS[:first]
        batch = rows[start:start + len(PRESETS)]
        for position, (preset, row) in enumerate(zip(order, batch), start=1):
            label = f"{preset} case {index + 1}"
            if (row["variant"], row["mode"], row["order"]) != (preset, preset, position):
                raise ValueError(f"Unexpected order or preset for {label}")
            if (row["input"], row["expected"], row["seed"]) != (case.input, case.expected, 42):
                raise ValueError(f"Unpaired input or seed for {label}")
            if row["input_ids"] != batch[0]["input_ids"] or row["max_new_tokens"] != MAX_NEW_TOKENS:
                raise ValueError(f"Unpaired token IDs or budget for {label}")
            score = score_answer(row["answer"], case.expected, row["finish_reason"])
            if any(row[key] != value for key, value in score.items()):
                raise ValueError(f"Inconsistent scores for {label}")
            if not (row["nodes"] >= row["draft_k"] > 0 and row["passes"] > 0
                    and row["verify_iters"] > 0 and row["accepted"] >= row["tokens"]
                    and isfinite(row["seconds"]) and row["seconds"] > 0):
                raise ValueError(f"Inconsistent verification or latency counts for {label}")
            if row["finish_reason"] == "stop" and row["tokens"] >= MAX_NEW_TOKENS:
                raise ValueError(f"Stop token cannot fit within the budget for {label}")
            if row["finish_reason"] == "length" and row["tokens"] != MAX_NEW_TOKENS:
                raise ValueError(f"Incorrect capped length for {label}")
            results[preset].append(row)
    return results


def summarize(results):
    reference = results[PRESETS[0]]
    summary = {}
    for preset, rows in results.items():
        outcomes = Counter(row["correct"] for row in rows)
        summary[preset] = dict(
            correct=outcomes[True],
            wrong=outcomes[False],
            capped=outcomes[None],
            identical_answers=sum(row["answer"] == base["answer"] for row, base in zip(rows, reference)),
            matching_outcomes=sum(row["correct"] is base["correct"] for row, base in zip(rows, reference)),
            median_seconds=median(row["seconds"] for row in rows),
            total_seconds=sum(row["seconds"] for row in rows),
            median_delta_seconds=median(row["seconds"] - base["seconds"] for row, base in zip(rows, reference)),
            verification_rows=sum(row["nodes"] for row in rows),
            drafted_positions=sum(row["draft_k"] for row in rows),
            verification_iterations=sum(row["verify_iters"] for row in rows),
            accepted_positions=sum(row["accepted"] for row in rows),
            forward_passes=sum(row["passes"] for row in rows),
        )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--output", help="Run the benchmark and write paired JSONL")
    selection.add_argument("--verify", help="Validate and summarize existing paired JSONL")
    args = parser.parse_args()
    path = args.verify or args.output
    if args.output:
        from basil_mlx import MLXEngine
        from compare_mlx import compare

        engine = MLXEngine()
        variants = {preset: (engine, preset) for preset in PRESETS}
        compare(variants, EXPANDED_CASES, path)

    print(json.dumps(summarize(validate(path)), indent=2))


if __name__ == "__main__":
    main()
