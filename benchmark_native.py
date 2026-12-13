"""Paired native runtime experiments on pinned Basil-1B, single-request warm inference."""
import argparse
from copy import copy
import json
from pathlib import Path

from basil_mlx import configure_gated, make_engine
from benchmark_apple_speed import suite
from benchmark_mac_tuning import measure, summarize
from benchmark_quality import score_answer

# Engine, entropy limit, stop when a prefix through EOS is final.
OPTIONS = {
    "control": ("fused-adaln", .75, False),
    "stop": ("fused-adaln", .75, True),
    "125": ("fused-adaln", 1.25, True),
    "150": ("fused-adaln", 1.50, True),
    "fused8_125": ("fused8", 1.25, True),
    "packed8": ("packed8", .75, False),
    "fused8": ("fused8", .75, False),
    "swift": ("swift", .75, False),
    "scheduled": ("scheduled", .75, False),
    "residual": ("residual", .75, False),
    "grouped": ("grouped", .75, False),
    "lookup": ("lookup", .75, False),
    "deep": ("deep", .75, False),
    "swift_lookup125": ("lookup", 1.25, True),
    "stack": ("scheduled-deep", .75, False),
    "stack125": ("scheduled-deep", 1.25, True),
}
TASKS = ("control", "125", "150", "fused8", "fused8_125")
TRIALS = {
    "selected": ("125", "swift_lookup125"),
    "combined": ("stack", "stack125"),
    "policy": ("control", "stop", "125", "150"),
    "precision": ("control", "packed8", "fused8", "fused8_125"),
    "engines": ("control", "swift", "scheduled", "residual", "grouped", "lookup", "deep"),
}


def build(names):
    loaded, engines = {}, {}
    for name in names:
        backend, threshold, stop = OPTIONS[name]
        key = "fused-adaln" if backend == "swift" else backend
        if key not in loaded:
            if key in ("residual", "grouped"):
                from deep_fused_mlx import DeepFusedEngine
                loaded[key] = DeepFusedEngine(grouped_modulation=key == "grouped",
                                               gelu_lookup=False)
            else:
                loaded[key] = make_engine(key)
        engine = copy(loaded[key])
        engine.reset_cache()
        configure_gated(engine, draft_cap=1, free_threshold=threshold, max_free=16,
                        swift_sampler=name in ("swift", "stack", "stack125", "swift_lookup125"), early_stop=stop)
        engines[name] = engine
    return engines


def run(trial, output):
    names = TRIALS[trial]
    engines = build(names)
    cases = suite(trial)
    for engine in engines.values():
        measure(engine, cases[0], 0, 64)
    rows = []
    with output.open("x") as stream:
        for offset, seed in enumerate((42, 43)):
            for i, case in enumerate(cases):
                j = (i + offset) % len(names)
                for name in names[j:] + names[:j]:
                    row = measure(engines[name], case, seed, 128)
                    row.update(variant=name, case=i, budget=128)
                    print(json.dumps(row), file=stream, flush=True)
                    rows.append(row)
    return rows


def validate(trial, rows):
    names = TRIALS[trial]
    cases = suite(trial)
    expected = {(v, i, s) for v in names for i in range(len(cases)) for s in (42, 43)}
    actual = {(r["variant"], r["case"], r["seed"]) for r in rows}
    if actual != expected or len(rows) != len(expected):
        raise ValueError("incomplete or duplicated native trial")
    for r in rows:
        case = cases[r["case"]]
        score = score_answer(r["answer"], case.expected, r["finish_reason"])
        if (r["expected"] != case.expected or r["budget"] != 128 or r["seconds"] <= 0
                or not 0 <= r["tokens"] <= 128 or any(r[k] != v for k, v in score.items())):
            raise ValueError("invalid request record")
    summarize(rows, names[0])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", choices=(*TRIALS, "tasks", "combined-tasks", "selected-tasks"))
    parser.add_argument("--datasets", type=Path, default=Path("../datasets"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.trial == "selected-tasks":
        from benchmark_speed_tasks import run_tasks, summarize as summarize_tasks
        control = args.output.with_name("native_tasks.jsonl")
        if not control.is_file():
            parser.error("selected-tasks requires the saved native_tasks.jsonl in the output directory")
        if not args.verify:
            engines = build(("swift_lookup125",))
            measure(engines["swift_lookup125"], suite("tasks")[0], 0, 64)
            run_tasks(engines, args.datasets, args.output)
        summarize_tasks([control, args.output], "control", (*TASKS, "swift_lookup125"))
    elif args.trial in ("tasks", "combined-tasks"):
        arms = TASKS if args.trial == "tasks" else TRIALS["combined"]
        from benchmark_speed_tasks import run_tasks, summarize as summarize_tasks
        if not args.verify:
            engines = build(arms)
            for engine in engines.values():
                measure(engine, suite("tasks")[0], 0, 64)
            run_tasks(engines, args.datasets, args.output)
        summarize_tasks([args.output], arms[0], arms)
    else:
        validate(args.trial, list(map(json.loads, args.output.read_text().splitlines()))
                 if args.verify else run(args.trial, args.output))
