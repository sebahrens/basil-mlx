"""Compare warm continuous MLX batches with independently seeded serial requests."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path
import platform
from statistics import median
from time import perf_counter

import mlx.core as mx

from basil_mlx import CHECKPOINTS, MLXEngine
from benchmark_quality import EXPANDED_CASES, MAX_NEW_TOKENS, score_answer
from continuous_mlx import ContinuousEngine, ContinuousRequest, generate_requests
from quality_batch import BatchEngine, generate_candidates

SEEDS = (42, 43)
THINK = False
MODE = "gated_of"
OUTPUT = Path("benchmarks/continuous_mlx.jsonl")


def timed(run):
    mx.synchronize()
    mx.reset_peak_memory()
    start = perf_counter()
    result = run()
    mx.synchronize()
    return result, perf_counter() - start, mx.get_peak_memory()


def request_row(engine, case, tokens, stats, active_s, queue_s, slot, peak):
    text = engine.inf.decode(tokens)
    return dict(answer=text, token_ids=tokens, tokens=len(tokens), finish_reason=stats.finish_reason,
                active_s=active_s, queue_s=queue_s, latency_s=active_s + queue_s,
                active_tokens_per_second=len(tokens) / active_s, slot=slot, peak_bytes=peak,
                passes=stats.forward_passes, nodes=stats.total_tree_nodes,
                **score_answer(text, case.expected, stats.finish_reason, think=THINK))


def run_serial(engine, cases, requests):
    rows, elapsed, passes = [], 0.0, 0
    for case, request in zip(cases, requests, strict=True):
        def generate():
            return generate_candidates(engine, request.prompt_ids, seeds=(request.seed,),
                                       max_new_tokens=request.max_new_tokens, mode=MODE,
                                       prefix_seed=request.prefix_seed)[0]

        (tokens, stats), seconds, peak = timed(generate)
        elapsed_before = elapsed
        elapsed += seconds
        passes += engine.batch_passes
        rows.append(request_row(engine, case, tokens, stats, seconds, elapsed_before, 0, peak))
    return rows, dict(seconds=elapsed, batch_passes=passes)


def run_continuous(engine, cases, requests, batch_size):
    results, seconds, peak = timed(lambda: generate_requests(engine, requests, batch_size=batch_size, mode=MODE))
    rows = [request_row(engine, case, result.tokens, result.stats, result.stats.elapsed_s,
                        result.queue_s, result.slot, peak)
            for case, result in zip(cases, results, strict=True)]
    return rows, dict(seconds=seconds, batch_passes=engine.batch_passes, joint_passes=engine.joint_passes,
                      mixed_block_passes=engine.mixed_block_passes, max_batch_requests=engine.max_batch_requests)


def validate(rows):
    keys = {(r["seed"], r["case"]) for r in rows}
    if keys != {(seed, index) for seed in SEEDS for index in range(len(EXPANDED_CASES))} or len(keys) != len(rows):
        raise ValueError("incomplete or duplicated benchmark pairs")
    for row in rows:
        expected_case = EXPANDED_CASES[row["case"]]
        if (row["input"], row["expected"], row["budget"]) != (expected_case.input, expected_case.expected, MAX_NEW_TOKENS):
            raise ValueError("unexpected benchmark input, target or token cap")
        for arm in ("serial", "continuous"):
            result = row[arm]
            count = result["tokens"]
            if (count != len(result["token_ids"]) or not 0 <= count <= row["budget"]
                    or result["finish_reason"] == "context_length"
                    or (result["finish_reason"] == "length") != (count == row["budget"])):
                raise ValueError("token count or finish reason violates the cap")
            score = score_answer(result["answer"], row["expected"], result["finish_reason"], think=row["think"])
            if any(result[key] != value for key, value in score.items()):
                raise ValueError("saved quality score differs from its answer")
            if not 0 < result["active_s"] <= result["latency_s"] <= row["batch"][arm]["seconds"] + 1e-6:
                raise ValueError("request time lies outside the measured window")
        if row["token_match"] != (row["serial"]["token_ids"] == row["continuous"]["token_ids"]):
            raise ValueError("saved token comparison differs from its outputs")
    for seed in SEEDS:
        group = [r for r in rows if r["seed"] == seed]
        first = group[0]
        if any(row["batch"] != first["batch"] for row in group):
            raise ValueError("batch measurements differ within the same iteration")
        if first["batch_size"] > 1:
            stats = first["batch"]["continuous"]
            if stats["max_batch_requests"] < 2 or stats["joint_passes"] == 0 or stats["mixed_block_passes"] == 0:
                raise ValueError("benchmark did not exercise joint forwards at different block positions")
        if first["batch_size"] < len(group):
            slots = [row["continuous"]["slot"] for row in group]
            if len(set(slots)) == len(slots):
                raise ValueError("benchmark did not recycle a slot")


def summarize(rows):
    for arm in ("serial", "continuous"):
        results = [r[arm] for r in rows]
        runs = {r["seed"]: r["batch"][arm] for r in rows}
        wall = sum(r["seconds"] for r in runs.values())
        tokens = sum(r["tokens"] for r in results)
        print(arm, dict(requests=len(results), tokens=tokens, wall_s=round(wall, 3),
                        requests_per_second=round(len(results) / wall, 3),
                        tokens_per_second=round(tokens / wall, 3),
                        active_tokens_per_second_median=round(median(r["active_tokens_per_second"] for r in results), 3),
                        median_active_s=round(median(r["active_s"] for r in results), 3),
                        median_latency_s=round(median(r["latency_s"] for r in results), 3),
                        correct=sum(r["correct"] is True for r in results),
                        capped=sum(r["finish_reason"] == "length" for r in results),
                        peak_mib=round(max(r["peak_bytes"] for r in results) / 2**20, 1),
                        batch_passes=sum(r["batch_passes"] for r in runs.values()),
                        joint_passes=sum(r.get("joint_passes", 0) for r in runs.values()),
                        mixed_block_passes=sum(r.get("mixed_block_passes", 0) for r in runs.values())))
    print(dict(token_matches=sum(r["token_match"] for r in rows),
               score_matches=sum(r["serial"]["correct"] == r["continuous"]["correct"] for r in rows),
               finish_matches=sum(r["serial"]["finish_reason"] == r["continuous"]["finish_reason"] for r in rows)))


def benchmark(output, batch_size, checkpoint):
    base = MLXEngine(checkpoint=checkpoint)
    serial, continuous = BatchEngine(base), ContinuousEngine(base)
    cases = EXPANDED_CASES
    tokenizer = base.inf.tokenizer
    prompts = [tokenizer.generation_prompt(tokenizer.prompt_ids(case.input), THINK, base.inf.align_block)
               for case in cases]
    if any(len(prompt) + MAX_NEW_TOKENS > base.max_seq for prompt in prompts):
        raise ValueError("benchmark prompt and cap exceed context")
    warm = [ContinuousRequest(prompt, 0, 16) for prompt in prompts[:2 * batch_size]]
    run_serial(serial, cases[:len(warm)], warm)
    run_continuous(continuous, cases[:len(warm)], warm, batch_size)

    rows = []
    for iteration, seed in enumerate(SEEDS):
        requests = [ContinuousRequest(prompt, seed, MAX_NEW_TOKENS) for prompt in prompts]
        runners = dict(serial=lambda: run_serial(serial, cases, requests),
                       continuous=lambda: run_continuous(continuous, cases, requests, batch_size))
        order = tuple(runners) if iteration % 2 == 0 else tuple(reversed(runners))
        measured = {arm: runners[arm]() for arm in order}
        batch = {arm: result[1] for arm, result in measured.items()}
        for index, (case, request) in enumerate(zip(cases, requests, strict=True)):
            ref = measured["serial"][0][index]
            candidate = measured["continuous"][0][index]
            row = dict(seed=seed, prefix_seed=request.prefix_seed, case=index, task=case.task,
                       input=case.input, expected=case.expected, prompt_tokens=len(request.prompt_ids),
                       budget=request.max_new_tokens, mode=MODE, think=THINK, order=order,
                       batch_size=batch_size, checkpoint=checkpoint, revision=base.checkpoint.revision,
                       mlx=version("mlx"), system=platform.mac_ver()[0], device=mx.device_info()["device_name"],
                       token_match=(ref["token_ids"] == candidate["token_ids"]), batch=batch,
                       serial=ref, continuous=candidate)
            rows.append(row)
            print(json.dumps(row), file=output, flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--checkpoint", choices=CHECKPOINTS, default="base")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--verify", action="store_true", help="Validate and summarize the saved records")
    args = parser.parse_args()
    if not 1 <= args.batch_size <= len(EXPANDED_CASES):
        parser.error("--batch-size must be between 1 and the number of cases")
    if args.verify:
        rows = [json.loads(line) for line in args.output.read_text().splitlines()]
    else:
        with args.output.open("w") as output:
            rows = benchmark(output, args.batch_size, args.checkpoint)
    validate(rows)
    summarize(rows)


if __name__ == "__main__":
    main()
