"""Paired Apple Silicon trials. Each row is one synchronized warm request."""
import argparse
from collections import Counter
from copy import copy
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform
from statistics import median
from time import perf_counter

import mlx.core as mx
import torch

from basil_mlx import configure_gated, decode, make_engine
from benchmark_quality import Case, EXPANDED_CASES, score_answer
from parallel_prefill import quality_cases

# Additional inputs fixed before measuring the new policies.
EXTRA = (
    Case("arithmetic", "What is 16 times 24?", "384"),
    Case("arithmetic", "Find 18 percent of 150.", "27"),
    Case("arithmetic", "Calculate 198 divided by 9 plus 13.", "35"),
    Case("reasoning", "A recipe uses 3 cups for 8 muffins. How many cups for 40 muffins?", "15"),
    Case("reasoning", "The time is 13:42. How many minutes until 15:11?", "89"),
    Case("reasoning", "A ticket costs $12. A group buys 7 tickets and receives $16 off the total. How much did they pay?", "68"),
    Case("code", "What does Python print? print(sum(i*i for i in range(5)))", "30"),
    Case("code", "What does Python print? print(len('banana'.replace('an', '')))", "2"),
    Case("code", "What does Python print? print([3, 8, 12, 17][-2])", "12"),
)

TRIALS = {
    "draft": ("fast", "fixed3", "adaptive"),
    "prefill": ("fast", "hybrid", "hybrid-adaptive"),
    "device": ("fast", "device"),
    "combined": ("hybrid", "hybrid-device"),
}


def cases(engine, trial):
    if trial not in ("prefill", "combined"):
        return EXPANDED_CASES + EXTRA
    short = quality_cases(engine)
    filler = "The depot logs weather observations each morning. "
    long = [Case(c.task, c.prompt.replace(filler * 48, filler * 240), c.expected) for c in short]
    return short + long


def engines(trial):
    base = make_engine("fast") if trial != "combined" else None
    hybrid = make_engine("hybrid") if trial in ("prefill", "combined") else None
    variants = {}
    for name in TRIALS[trial]:
        # Reuse immutable weights but keep caches and policy state independent.
        engine = copy(hybrid if name.startswith("hybrid") else base)
        engine.reset_cache()
        configure_gated(engine, draft_cap=3 if name == "fixed3" else None,
                        adaptive=name.endswith("adaptive"), device_sampler=name.endswith("device"))
        variants[name] = engine
    return variants


def measure(engine, case, seed, budget):
    torch.manual_seed(seed)
    mx.random.seed(seed)
    mx.synchronize()
    mx.reset_peak_memory()
    start = perf_counter()
    ids = engine.inf.build_prompt(case.input, budget, think=False)
    text, stats = decode(engine, ids, mode="gated_of", max_new_tokens=budget, think=False)
    mx.synchronize()
    seconds = perf_counter() - start
    # MLX emits an int32 token and two float32 scores for every position
    # of the initial state and each verifier row. Count only output payload,
    # excluding caches, command scheduling and host-to-device inputs.
    if hasattr(stats, "host_bytes"):
        transfer = dict(host_bytes=stats.host_bytes, host_reads=stats.host_reads,
                        decision_reads=stats.decision_reads, token_reads=stats.token_reads)
    else:
        filled = len(ids) % engine.B_sz + stats.tokens + int(stats.finish_reason == "stop")
        blocks = (filled + engine.B_sz - 1) // engine.B_sz
        transfer = dict(host_bytes=(blocks + stats.total_tree_nodes) * engine.B_sz * 12)
    if hasattr(stats, "ane_calls"):
        transfer.update({k: v for k, v in vars(stats).items() if k.startswith("ane_")})
    return dict(**transfer, seed=seed, prompt_tokens=len(ids), prompt_sha256=sha256(json.dumps(ids).encode()).hexdigest(),
                revision=engine.checkpoint.revision, answer=text, expected=case.expected,
                finish_reason=stats.finish_reason, tokens=stats.tokens, seconds=seconds,
                peak_bytes=mx.get_peak_memory(), passes=stats.forward_passes, nodes=stats.total_tree_nodes,
                accepted=stats.total_accepted, drafted=stats.total_draft_k,
                **score_answer(text, case.expected, stats.finish_reason))


def validate_trial(rows, trial):
    """Reject incomplete matrices and duplicate runs, including missing arms."""
    count = 6 if trial in ("combined", "prefill") else len(EXPANDED_CASES) + len(EXTRA)
    expected = {(variant, i, seed) for variant in TRIALS[trial]
                for i in range(count) for seed in (42, 43)}
    actual = {(r["variant"], r["case"], r["seed"]) for r in rows}
    if actual != expected or len(rows) != len(expected):
        raise ValueError(f"Incomplete or duplicated {trial} matrix")
    for r in rows:
        score = score_answer(r["answer"], r["expected"], r["finish_reason"])
        if (r["trial"] != trial or r["seconds"] <= 0 or not 0 <= r["tokens"] <= r["budget"]
                or any(r[k] != v for k, v in score.items())):
            raise ValueError("Bad trial record")


def summarize(rows, control_name="fast"):
    def key(r):
        return r["case"], r["seed"]
    control = {key(r): r for r in rows if r["variant"] == control_name}
    if not control:
        raise ValueError("missing control")
    for name in dict.fromkeys(r["variant"] for r in rows):
        group = [r for r in rows if r["variant"] == name]
        if Counter(map(key, group)) != Counter(control.keys()):
            raise ValueError(f"unmatched cases for {name}")
        for r in group:
            ref = control[key(r)]
            for field in ("revision", "prompt_sha256", "expected", "budget"):
                if ref[field] != r[field]:
                    raise ValueError(f"{field} mismatch")
        times = [r["seconds"] for r in group]
        print(name, dict(n=len(group), tps=round(sum(r["tokens"] for r in group) / sum(times), 2),
                         median_s=round(median(times), 4), total_s=round(sum(times), 3),
                         correct=sum(r["correct"] is True for r in group),
                         capped=sum(r["finish_reason"] != "stop" for r in group),
                         identical=sum(r["answer"] == control[key(r)]["answer"] for r in group),
                         nodes=sum(r["nodes"] for r in group),
                         peak_mib=round(max(r["peak_bytes"] for r in group) / 2**20)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", choices=TRIALS)
    parser.add_argument("output", type=Path)
    parser.add_argument("--verify", action="store_true", help="Validate a saved run without inference")
    args = parser.parse_args()
    if args.verify:
        saved = [json.loads(line) for line in args.output.read_text().splitlines()]
        validate_trial(saved, args.trial)
        summarize(saved, TRIALS[args.trial][0])
        return
    rows = []
    with args.output.open("x") as out:
        variants = engines(args.trial)
        names = list(variants)
        suite = cases(variants[names[0]], args.trial)
        for engine in variants.values():
            measure(engine, EXPANDED_CASES[0], 0, 64)
        for n, seed in enumerate((42, 43)):
            for i, case in enumerate(suite):
                offset = (n + i) % len(names)
                for order, name in enumerate(names[offset:] + names[:offset]):
                    row = measure(variants[name], case, seed, 128)
                    row.update(case=i, task=case.task, trial=args.trial, variant=name, order=order,
                               budget=128, mlx=version("mlx"), system=platform.mac_ver()[0])
                    rows.append(row)
                    print(json.dumps(row), file=out, flush=True)
    validate_trial(rows, args.trial)
    summarize(rows, names[0])


if __name__ == "__main__":
    main()
