"""Sweep MLX verifier draft caps with the standard gated acceptance rules."""

import argparse
from copy import copy
from statistics import median

from basil_mlx import MLXEngine
from benchmark_quality import BASE_CASES, EXPANDED_CASES
from compare_mlx import compare


DRAFT_CAPS = (3, 5, 7, 11)


def summary(rows):
    # The sampler counts all commits, including the remainder of the EOS block.
    accepted = sum(row["accepted"] for row in rows)
    return dict(
        verifier_rows_per_accepted=round(sum(row["nodes"] for row in rows) / accepted, 3),
        median_seconds=round(median(row["seconds"] for row in rows), 3),
        correct=sum(row["correct"] is True for row in rows),
        completed=sum(row["correct"] is not None for row in rows),
        capped=sum(row["correct"] is None for row in rows),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="benchmark_draft_width.jsonl")
    args = parser.parse_args()

    base = MLXEngine()
    variants = {}
    for cap in DRAFT_CAPS:
        engine = copy(base)
        # The shared sampler reserves one row beyond the draft cap for a leaf.
        engine.buckets = (cap + 1,)
        variants[f"cap{cap}"] = (engine, "gated_of")

    held_out = {case.input for case in EXPANDED_CASES if case not in BASE_CASES}
    for name, rows in compare(variants, EXPANDED_CASES, args.output).items():
        print(name, "all cases", summary(rows))
        print(name, "held-out cases", summary([row for row in rows if row["input"] in held_out]))


if __name__ == "__main__":
    main()
