"""Run the two frozen profiles or audit and archive one completed pair."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

from quality_data import SUITES, load_cases
from quality_report import paired, summarize
from quality_runner import read_run, run_arm

PROFILES = {"control": (False, 128), "thinking": (True, 768)}


def archive(suite, data, runs, output):
    cases = load_cases(suite, data)
    expected = {c.case_id: c.sample_sha256 for c in cases}
    dev = {c.case_id for c in cases if c.partition == "development"}
    arms = {}
    records = []
    version = None
    for arm, (think, budget) in PROFILES.items():
        with (runs / f"{suite}-{arm}.jsonl").open("rb") as stream:
            manifest, rows = read_run(stream)
        controls = dict(suite=suite, seed=42, arm=arm, think=think, budget=budget,
                        mode="gated_of", engine="FastEngine", partition="all",
                        checkpoint="Rhine-AI/basil-1b", cases=expected)
        if manifest is None or any(manifest[k] != v for k, v in controls.items()):
            raise ValueError(f"{suite}/{arm} unexpected controls or cases")
        if rows.keys() != expected.keys():
            raise ValueError(f"{suite}/{arm} has {len(rows)} of {len(expected)} cases")
        current = tuple(manifest[k] for k in ("revision", "scorer_sha256", "measurement_sha256", "device"))
        if version is not None and version != current:
            raise ValueError("inconsistent versions across arms")
        version = current
        records.append(manifest)
        arms[arm] = {}
        for case in cases:
            row = rows[case.case_id]
            if (row["case_partition"] != case.partition or row["reference"] != case.data
                    or row["tokens"] != row["reasoning_tokens"] + row["answer_tokens"]
                    or row["tokens"] > budget):
                raise ValueError(f"inconsistent record for {case.case_id}")
            if case.case_id in dev:
                arms[arm][42, case.case_id] = row
            # The manifest gives the source hash for rejoining each reference.
            records.append({k: v for k, v in row.items() if k not in ("reference", "prompt")})
    output.mkdir(parents=True, exist_ok=True)
    raw = b"".join((json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n").encode() for r in records)
    (output / f"{suite}.jsonl.gz").write_bytes(gzip.compress(raw, mtime=0))
    summary = dict(suite=suite, paired_cases=len(expected), partition="development",
                   reserved=len(expected)-len(dev), uncompressed_sha256=hashlib.sha256(raw).hexdigest(),
                   arms={k: summarize(list(v.values()), len(dev)) for k, v in arms.items()},
                   paired=paired(arms["control"], arms["thinking"], len(dev)))
    (output / f"{suite}.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=SUITES)
    parser.add_argument("data", type=Path)
    parser.add_argument("runs", type=Path)
    parser.add_argument("--archive", type=Path)
    args = parser.parse_args()
    if args.archive:
        print(json.dumps(archive(args.suite, args.data, args.runs, args.archive), indent=2))
        return
    from fast_mlx import FastEngine
    engine = FastEngine()
    for arm, (think, cap) in PROFILES.items():
        run_arm(engine, args.suite, args.data, args.runs / f"{args.suite}-{arm}.jsonl",
                arm=arm, think=think, budget=cap)


if __name__ == "__main__":
    main()
