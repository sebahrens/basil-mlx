"""Warm single-request Basil benchmark. Print JSONL with outputs and timings."""

import argparse
import json
from importlib.metadata import version
from time import perf_counter

from benchmark_quality import BASE_CASES, EXPANDED_CASES, MAX_NEW_TOKENS, replay_legacy, score_answer

CASES = [(case.prompt, case.expected) for case in BASE_CASES]


def load_backend(backend):
    import mlx.core as mx
    import torch

    from basil_infer import generate, generate_ancestral, load_basil_checkpoint
    from basil_mlx import MLXEngine, REVISION

    if backend == "mlx":
        engine = MLXEngine()
        inference = engine.inf

        def sample(prompt_ids):
            return generate(engine, prompt_ids, mode="gated_of", max_new_tokens=MAX_NEW_TOKENS, think=False)

        sync = mx.synchronize
        precision, sampler = "bfloat16", "gated_of"
        runtime = version("mlx")
    else:
        inference = load_basil_checkpoint("Rhine-AI/basil-1b", device="mps", revision=REVISION)

        def sample(prompt_ids):
            return generate_ancestral(inference, prompt_ids, steps_per_block=32, max_new_tokens=MAX_NEW_TOKENS, think=False)

        sync = torch.mps.synchronize
        precision, sampler = "float32", "ancestral"
        runtime = torch.__version__

    sample(inference.build_prompt("What is 1 plus 1?", MAX_NEW_TOKENS, think=False))
    sync()

    def measure(case, seed, order=None):
        torch.manual_seed(seed)
        mx.random.seed(seed)
        sync()
        start = perf_counter()
        prompt_ids = inference.build_prompt(case.input, MAX_NEW_TOKENS, think=False)
        answer, stats = sample(prompt_ids)
        sync()
        elapsed = perf_counter() - start
        row = dict(backend=backend, precision=precision, sampler=sampler, runtime=runtime,
                   revision=REVISION, seed=seed, prompt=case.prompt, expected=case.expected,
                   task=case.task, input=case.input, input_ids=prompt_ids, answer=answer,
                   finish_reason=stats.finish_reason, seconds=elapsed, tokens=stats.tokens,
                   passes=stats.forward_passes, max_new_tokens=MAX_NEW_TOKENS, order=order)
        row.update(score_answer(answer, case.expected, stats.finish_reason))
        print(json.dumps(row), flush=True)

    return measure


def run(backend):
    measure = load_backend(backend)
    for seed in (42, 43):
        for case in BASE_CASES:
            measure(case, seed)


def run_expanded(seed=None):
    measure = {backend: load_backend(backend) for backend in ("mps", "mlx")}
    for seed_index, actual_seed in enumerate((42, 43)):
        if seed is not None and actual_seed != seed:
            continue
        for case_index, case in enumerate(EXPANDED_CASES):
            order = ("mps", "mlx")
            if (seed_index * len(EXPANDED_CASES) + case_index) % 2:
                order = order[::-1]
            for position, backend in enumerate(order, start=1):
                measure[backend](case, actual_seed, position)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=argparse.FileType("r"), help="Rescore legacy benchmark JSONL")
    parser.add_argument("--expanded", action="store_true", help="Run paired expanded cases")
    parser.add_argument("--seed", type=int, choices=(42, 43), help="Run one seed of the expanded benchmark")
    args = parser.parse_args()
    if args.seed is not None and not args.expanded:
        parser.error("--seed requires --expanded")
    if args.replay:
        with args.replay as source:
            for line in source:
                print(json.dumps(replay_legacy(json.loads(line))))
        return
    if args.expanded:
        run_expanded(args.seed)
    else:
        run("mps")
        run("mlx")


if __name__ == "__main__":
    main()
