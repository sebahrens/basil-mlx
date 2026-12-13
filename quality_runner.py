"""Stream and resume one arm of a paired quality evaluation."""

from __future__ import annotations

import argparse
import fcntl
import importlib
import json
import os
import platform
from hashlib import sha256
from pathlib import Path

from quality_data import PARTITIONS, SUITES, load_cases


def signature(value):
    canonical = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(canonical.encode()).hexdigest()


def read_run(stream, *, repair=False):
    """Read newline-committed records, discarding an interrupted final write."""
    records = []
    while line := stream.readline():
        if not line.endswith(b"\n"):
            if repair:
                stream.seek(-len(line), os.SEEK_CUR)
                stream.truncate()
            break
        records.append(json.loads(line))
    if not records:
        return None, {}
    manifest, *rows = records
    if manifest.get("type") != "manifest" or manifest.get("schema") != 1:
        raise ValueError("invalid run manifest")
    if signature({key: value for key, value in manifest.items() if key != "run_id"}) != manifest.get("run_id"):
        raise ValueError("run manifest signature mismatch")
    cases = manifest["cases"]
    by_case = {}
    for row in rows:
        case_id = row["case_id"]
        if row.get("type") != "result" or row.get("run_id") != manifest["run_id"]:
            raise ValueError(f"record {case_id} belongs to a different run")
        if case_id not in cases or row.get("sample_sha256") != cases[case_id] or case_id in by_case:
            raise ValueError(f"unknown, changed, or duplicate case {case_id}")
        for field in ("suite", "arm", "seed", "partition", "checkpoint", "revision",
                      "think", "budget", "mode"):
            if row.get(field) != manifest[field]:
                raise ValueError(f"record {case_id} has inconsistent {field}")
        by_case[case_id] = row
    return manifest, by_case


def append_record(stream, record):
    stream.write((json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n").encode())
    stream.flush()
    os.fsync(stream.fileno())


def _source_sha256(module):
    return sha256(Path(module.__file__).read_bytes()).hexdigest()


def _manifest(engine, cases, scorer, metrics, **controls):
    manifest = dict(
        type="manifest", schema=1, **controls,
        cases={case.case_id: case.sample_sha256 for case in cases},
        scorer_sha256=_source_sha256(scorer),
        measurement_sha256=_source_sha256(metrics),
        engine=type(engine).__name__,
        device=f"{platform.system()} {platform.release()} {platform.machine()}",
    )
    return {**manifest, "run_id": signature(manifest)}


def _result(metrics, scorer, engine, case, manifest):
    prompt = scorer.prompt(case)
    options = {key: manifest[key] for key in ("budget", "think", "seed", "mode")}
    try:
        observed = metrics.measure(engine, prompt, **options)
    except ValueError as exc:
        if str(exc) != "prompt and budget exceed context, refusing silent truncation":
            raise
        observed = dict(finish_reason="context_length", answer="", tokens=0, seconds=0.0,
                        peak_bytes=None, passes=0, nodes=0, accepted=0, reasoning_tokens=0, answer_tokens=0)
    finish = observed["finish_reason"]
    capped = finish in ("length", "context_length")
    if capped:
        grade = {"status": "capped", "correct": None, "prediction": None}
    elif finish == "stop":
        grade = scorer.grade(case, observed["answer"])
        if grade["status"] in ("infrastructure_error", "unsupported"):
            grade = {**grade, "correct": None}
    else:
        raise ValueError(f"unexpected finish reason {finish!r}")
    controls = {key: manifest[key] for key in (
        "suite", "arm", "seed", "partition", "checkpoint", "revision", "think", "budget", "mode",
    )}
    return dict(
        type="result", run_id=manifest["run_id"], case_id=case.case_id,
        sample_sha256=case.sample_sha256, case_partition=case.partition,
        prompt=prompt, reference=case.data, **{**observed, **grade, **controls},
        truncated=capped,
    )


def run_arm(engine, suite, dataset_dir, output, *, arm, think, budget, seed=42,
            mode="gated_of", partition="all", checkpoint=None, revision=None):
    """Append the missing cases for one exact configuration using an existing engine."""
    if budget < 1:
        raise ValueError("budget must be positive")
    scorer = importlib.import_module(f"quality_{suite}")
    metrics = importlib.import_module("quality_metrics")
    cases = load_cases(suite, dataset_dir, partition)
    model = getattr(engine, "checkpoint", None)
    selected_checkpoint = getattr(model, "repo_id", "Rhine-AI/basil-1b")
    selected_revision = getattr(model, "revision", None)
    if selected_revision is None:
        from basil_mlx import REVISION
        selected_revision = REVISION
    if checkpoint not in (None, selected_checkpoint) or revision not in (None, selected_revision):
        raise ValueError("requested checkpoint metadata disagrees with the engine")
    manifest = _manifest(
        engine, cases, scorer, metrics, suite=suite, arm=arm, think=think, budget=budget,
        seed=seed, mode=mode, partition=partition, checkpoint=selected_checkpoint, revision=selected_revision,
    )
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        stream.seek(0)
        previous, done = read_run(stream, repair=True)
        if previous is None:
            append_record(stream, manifest)
        elif previous != manifest:
            raise ValueError(f"incompatible resume for {path}")
        for case in cases:
            if case.case_id not in done:
                row = _result(metrics, scorer, engine, case, manifest)
                append_record(stream, row)
                done[case.case_id] = row
    return list(done.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=SUITES, required=True)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--partition", choices=("all", *PARTITIONS), default="all")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--arm", required=True)
    parser.add_argument("--think", action=argparse.BooleanOptionalAction, required=True)
    parser.add_argument("--budget", type=int, required=True)
    parser.add_argument("--mode", default="gated_of")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint", choices=("base", "tsd"), default="base")
    parser.add_argument("--revision", help="Expected immutable revision for the selected checkpoint")
    args = parser.parse_args()
    from basil_infer.samplers import DECODE_PRESETS
    from basil_mlx import MLXEngine

    if args.mode not in DECODE_PRESETS or DECODE_PRESETS[args.mode][0] not in ("gated_of", "eb_ssd"):
        parser.error(f"unsupported measurement mode {args.mode!r}")
    engine = MLXEngine() if args.checkpoint == "base" else MLXEngine(checkpoint=args.checkpoint)
    rows = run_arm(
        engine, args.suite, args.dataset_dir, args.output, arm=args.arm, think=args.think,
        budget=args.budget, seed=args.seed, mode=args.mode, partition=args.partition, revision=args.revision,
    )
    print(json.dumps(dict(suite=args.suite, arm=args.arm, seed=args.seed, cases=len(rows))))


if __name__ == "__main__":
    main()
