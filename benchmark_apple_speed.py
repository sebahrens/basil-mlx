"""Warm serial generation on a fixed, paired Basil question set."""
import argparse
from copy import copy
import json
from pathlib import Path

from basil_mlx import configure_gated, make_engine
from benchmark_mac_tuning import EXTRA, EXPANDED_CASES, measure, summarize
from benchmark_quality import score_answer

# engine, draft cap, free threshold, max free, in execution order
OPTIONS = {
    "fast": ("fast", 11, None, None),
    "cap3": ("fast", 3, None, None),
    "cap2": ("fast", 2, None, None),
    "cap1": ("fast", 1, None, None),
    "gate030": ("fast", 3, .3, 6),
    "gate050": ("fast", 3, .5, 6),
    "gate075": ("fast", 1, .75, 16),
    "gate100": ("fast", 1, 1., 16),
    "packed4": ("packed4", 1, None, None),
    "packed8": ("packed8", 1, None, None),
    "fused": ("fused", 1, None, None),
    "adaln075": ("fused-adaln", 1, .75, 16),
    "adaln100": ("fused-adaln", 1, 1., 16),
    "fused100": ("fused", 1, 1., 16),
    "int4_100": ("packed4", 1, 1., 16),
    "int8_100": ("packed8", 1, 1., 16),
}
ARMS = {
    "narrow": ("cap3", "cap2", "cap1"),
    "threshold": ("cap3", "gate030", "gate050"),
    "speed": ("fast", "cap1", "gate075", "gate100"),
    "combined": ("gate100", "fused100", "adaln100", "int4_100", "int8_100"),
    "selected": ("gate075", "adaln075"),
    "kernels": ("cap1", "packed4", "packed8", "fused"),
}


def build(trial):
    variants, loaded = {}, {}
    for name in ARMS[trial]:
        backend, cap, gate, limit = OPTIONS[name]
        if backend not in loaded:
            loaded[backend] = make_engine(backend)
        engine = copy(loaded[backend])
        engine.reset_cache()
        configure_gated(engine, draft_cap=cap, free_threshold=gate, max_free=limit)
        variants[name] = engine
    return variants


def suite(trial):
    return EXPANDED_CASES + EXTRA


def validate(trial, rows):
    cases = suite(trial)
    expected = {(v, i, s) for v in ARMS[trial] for i in range(len(cases)) for s in (42, 43)}
    actual = {(r["variant"], r["case"], r["seed"]) for r in rows}
    if actual != expected or len(rows) != len(expected):
        raise ValueError("incomplete or duplicated trial")
    for r in rows:
        case = cases[r["case"]]
        score = score_answer(r["answer"], case.expected, r["finish_reason"])
        if (r["expected"] != case.expected or r["budget"] != 128 or r["seconds"] <= 0
                or not 0 <= r["tokens"] <= 128 or any(r[k] != v for k, v in score.items())):
            raise ValueError("invalid request record")
    summarize(rows, ARMS[trial][0])


def run(trial, output):
    variants = build(trial)
    rows = []
    for engine in variants.values():
        measure(engine, EXPANDED_CASES[0], 0, 64)
    with output.open("x") as stream:
        names = ARMS[trial]
        for offset, seed in enumerate((42, 43)):
            for i, case in enumerate(suite(trial)):
                start = (i + offset) % len(names)
                for v in names[start:] + names[:start]:
                    row = measure(variants[v], case, seed, 128)
                    row.update(variant=v, case=i, budget=128)
                    print(json.dumps(row), file=stream, flush=True)
                    rows.append(row)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", choices=ARMS)
    parser.add_argument("output", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify:
        rows = [json.loads(line) for line in args.output.read_text().splitlines()]
    else:
        rows = run(args.trial, args.output)
    validate(args.trial, rows)
