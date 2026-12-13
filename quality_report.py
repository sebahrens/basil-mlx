"""Report paired accuracy, coverage, inference cost, and clustered uncertainty."""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean, median

from quality_runner import read_run


def _point(row):
    # A capped attempt cannot return a verified answer. Invalid output is a
    # model failure, while scorer limitations and infrastructure are unscored.
    if row["status"] in ("infrastructure_error", "unsupported"):
        return None
    return int(row["correct"] is True)


def _rate(numerator, denominator):
    return numerator / denominator if denominator else None


def summarize(rows, expected):
    statuses = Counter(row["status"] for row in rows)
    points = [point for row in rows if (point := _point(row)) is not None]
    completed = [point for row in rows if row["finish_reason"] == "stop"
                 and (point := _point(row)) is not None]
    times = sorted(row["seconds"] for row in rows if row["seconds"] > 0)
    peaks = [row["peak_bytes"] for row in rows if row["peak_bytes"] is not None]
    return dict(
        expected=expected, observed=len(rows), missing=expected - len(rows),
        coverage=_rate(len(rows), expected), status_counts=dict(statuses),
        capped=statuses["capped"], invalid=statuses["invalid"],
        infrastructure_errors=statuses["infrastructure_error"], unsupported=statuses["unsupported"],
        correct=sum(points), accuracy=_rate(sum(points), len(points)), accuracy_denominator=len(points),
        completed_accuracy=_rate(sum(completed), len(completed)), completed_scored=len(completed),
        median_seconds=median(times) if times else None,
        p95_seconds=times[math.ceil(0.95 * len(times)) - 1] if times else None,
        tokens_per_second=_rate(sum(row["tokens"] for row in rows), sum(times)),
        generated_tokens=sum(row["tokens"] for row in rows),
        reasoning_tokens=sum(row["reasoning_tokens"] for row in rows),
        answer_tokens=sum(row["answer_tokens"] for row in rows),
        peak_bytes=max(peaks, default=None),
    )


def paired(left, right, expected, *, draws=2000, seed=42):
    """Pair by (seed, case ID), then bootstrap the mean of per-case effects."""
    matched = left.keys() & right.keys()
    clusters = defaultdict(list)
    for key in sorted(matched):
        before, after = _point(left[key]), _point(right[key])
        if before is not None and after is not None:
            clusters[key[1]].append(after - before)
    effects = [fmean(cluster) for cluster in clusters.values()]
    interval = None
    if effects:
        rng = random.Random(seed)
        sample = sorted(fmean(rng.choices(effects, k=len(effects))) for _ in range(draws))
        interval = [sample[int((draws - 1) * p)] for p in (0.025, 0.975)]
    eligible = sum(map(len, clusters.values()))
    return dict(
        expected_pairs=expected, matched_pairs=len(matched), eligible_pairs=eligible,
        unscored_pairs=len(matched) - eligible, missing_control=expected - len(left),
        missing_treatment=expected - len(right), unique_paired_cases=len(effects),
        accuracy_delta=fmean(effects) if effects else None, accuracy_delta_ci95=interval,
    )


def report(paths, *, control="control", draws=2000):
    if draws < 1:
        raise ValueError("bootstrap draws must be positive")
    groups = defaultdict(list)
    for path in paths:
        with Path(path).open("rb") as stream:
            manifest, rows = read_run(stream)
        if manifest is None:
            raise ValueError(f"no committed manifest in {path}")
        groups[manifest["suite"], manifest["partition"]].append((manifest, rows))

    output = []
    for (suite, partition), runs in sorted(groups.items()):
        first = runs[0][0]
        case_config = ("cases", "scorer_sha256", "measurement_sha256")
        arms = {}
        seen = set()
        all_seeds = set()
        for manifest, rows in runs:
            if any(manifest[field] != first[field] for field in case_config):
                raise ValueError(f"incompatible case or scoring manifests for {suite}/{partition}")
            arm, seed = manifest["arm"], manifest["seed"]
            if (arm, seed) in seen:
                raise ValueError(f"duplicated run for {suite}/{partition}/{arm}/{seed}")
            seen.add((arm, seed))
            all_seeds.add(seed)
            controls = {key: manifest[key] for key in (
                "checkpoint", "revision", "engine", "mode", "budget", "think", "device",
            )}
            entry = arms.setdefault(arm, {"controls": controls, "rows": {}})
            if controls != entry["controls"]:
                raise ValueError(f"inconsistent controls across seeds for {arm}")
            entry["rows"].update({(seed, case_id): row for case_id, row in rows.items()})

        cases = len(first["cases"])
        expected = cases * len(all_seeds)
        output.append(dict(
            suite=suite, partition=partition, cases=cases, seeds=sorted(all_seeds),
            metric="pass@1" if suite in ("humaneval", "mbpp") else "accuracy",
            arms={
                arm: {"controls": value["controls"], **summarize(list(value["rows"].values()), expected)}
                for arm, value in sorted(arms.items())
            },
            pairs={
                arm: paired(arms.get(control, {"rows": {}})["rows"], value["rows"], expected, draws=draws)
                for arm, value in sorted(arms.items()) if arm != control
            },
        ))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--control", default="control")
    parser.add_argument("--draws", type=int, default=2000)
    args = parser.parse_args()
    print(json.dumps(report(args.paths, control=args.control, draws=args.draws), indent=2))


if __name__ == "__main__":
    main()
