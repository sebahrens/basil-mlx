"""Check a selected short-prompt configuration on separate, pinned development tasks."""
import argparse
import hashlib
import importlib
import json
from pathlib import Path
from time import perf_counter

import mlx.core as mx
import torch

from basil_mlx import configure_gated, decode, make_engine
from benchmark_apple_speed import OPTIONS
from benchmark_mac_tuning import EXPANDED_CASES, measure
from quality_data import load_cases

SUITES = ("gsm8k", "math500", "humaneval", "mbpp")


def selected_cases(suite, root):
    def rank(c):
        return hashlib.sha256(f"apple-speed-v1:{c.case_id}".encode()).digest()
    return sorted(load_cases(suite, root, "development"), key=rank)[:12]


def request(engine, prompt, seed):
    torch.manual_seed(seed)
    mx.random.seed(seed)
    mx.synchronize()
    start = perf_counter()
    ids = engine.inf.build_prompt(prompt, 128, think=False)
    answer, stats = decode(engine, ids, mode="gated_of", think=False, max_new_tokens=128)
    mx.synchronize()
    return dict(seed=seed, budget=128, revision=engine.checkpoint.revision,
                prompt_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                seconds=perf_counter()-start, tokens=stats.tokens, finish_reason=stats.finish_reason,
                answer=answer)


def summarize(paths, control_name="fast", expected_arms=None):
    rows = [json.loads(line) for path in paths for line in path.read_text().splitlines()]
    arms = sorted({r["variant"] for r in rows})
    if expected_arms is not None and set(arms) != set(expected_arms):
        raise ValueError("missing or unexpected task arm")
    controls = {(r["suite"], r["case_id"]): r for r in rows if r["variant"] == control_name}
    expected = {(arm, suite, case_id) for arm in arms for suite, case_id in controls}
    if (len(arms) < 2 or any(sum(s == suite for s, _ in controls) != 12 for suite in SUITES)
            or len(controls) != 48 or len(rows) != len(expected)
            or {(r["variant"], r["suite"], r["case_id"]) for r in rows} != expected):
        raise ValueError("incomplete or duplicated task matrix")
    for row in rows:
        control = controls[row["suite"], row["case_id"]]
        if (row["budget"] != 128 or row["seed"] != 42 or row["seconds"] <= 0
                or not 0 <= row["tokens"] <= 128
                or row["status"] not in {"correct", "wrong", "invalid", "unsupported", "capped"}
                or (row["finish_reason"] == "stop") == (row["status"] == "capped")
                or any(row[k] != control[k] for k in ("revision", "prompt_sha256"))):
            raise ValueError("invalid task record")
    for name in arms:
        group = [r for r in rows if r["variant"] == name]
        print(name, dict(tps=round(sum(r["tokens"] for r in group) / sum(r["seconds"] for r in group), 2),
                         correct=sum(r["status"] == "correct" for r in group),
                         capped=sum(r["status"] == "capped" for r in group),
                         by_suite={s: sum(r["status"] == "correct" for r in group if r["suite"] == s)
                                   for s in SUITES}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--candidate", choices=("gate075", "gate100", "adaln075"), default="gate100")
    parser.add_argument("--candidate-only", action="store_true", help="Reuse a saved paired control")
    parser.add_argument("--verify", nargs="*", type=Path, help="Validate output and optional extra arms")
    args = parser.parse_args()
    if args.verify is not None:
        return summarize([args.output, *args.verify])
    arms = (args.candidate,) if args.candidate_only else ("fast", args.candidate)
    variants = {}
    for name in arms:
        backend, cap, gate, limit = OPTIONS[name]
        variants[name] = make_engine(backend)
        configure_gated(variants[name], draft_cap=cap, free_threshold=gate, max_free=limit)
        measure(variants[name], EXPANDED_CASES[0], 0, 64)
    run_tasks(variants, args.datasets, args.output)


def run_tasks(variants, datasets, output):
    arms = tuple(variants)
    with output.open("x") as out:
        for suite in SUITES:
            scorer = importlib.import_module("quality_" + suite)
            for i, case in enumerate(selected_cases(suite, datasets)):
                prompt = scorer.prompt(case)
                start = i % len(arms)
                paired = {name: request(variants[name], prompt, 42)
                          for name in arms[start:] + arms[:start]}
                assert len({r["prompt_sha256"] for r in paired.values()}) == 1
                for name, r in paired.items():
                    status = scorer.grade(case, r["answer"])["status"] if r["finish_reason"] == "stop" else "capped"
                    r.update(variant=name, suite=suite, case_id=case.case_id, status=status,
                             answer_sha256=hashlib.sha256(r.pop("answer").encode()).hexdigest())
                    print(json.dumps(r), file=out, flush=True)
            print(suite, "complete", flush=True)


if __name__ == "__main__":
    main()
