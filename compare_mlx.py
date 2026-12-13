"""Paired warm decoder trials. Pass a mapping of names to (engine, preset)."""
import json
from statistics import median
from time import perf_counter

import mlx.core as mx
import torch

from basil_infer import generate
from benchmark_quality import MAX_NEW_TOKENS, score_answer


def compare(variants, cases, output, seeds=(42,)):
    """Rotate run order within a case and retain every answer for review."""
    results = {name: [] for name in variants}
    names = list(variants)
    for engine, mode in variants.values():
        generate(engine, "What is 1 plus 1?", mode=mode, think=False, max_new_tokens=64)
    with open(output, "w") as stream:
        for repeat, seed in enumerate(seeds):
            for j, case in enumerate(cases):
                first = (j + repeat) % len(names)
                order = names[first:] + names[:first]
                for position, name in enumerate(order, start=1):
                    engine, mode = variants[name]
                    torch.manual_seed(seed)
                    mx.random.seed(seed)
                    mx.synchronize()
                    mx.reset_peak_memory()
                    start = perf_counter()
                    input_ids = engine.inf.build_prompt(case.input, MAX_NEW_TOKENS, think=False)
                    answer, stats = generate(engine, input_ids, mode=mode, think=False,
                                             max_new_tokens=MAX_NEW_TOKENS)
                    mx.synchronize()
                    elapsed = perf_counter() - start
                    row = dict(variant=name, mode=mode, seed=seed, input=case.input,
                               checkpoint=engine.checkpoint.repo_id, revision=engine.checkpoint.revision,
                               input_ids=input_ids, order=position, max_new_tokens=MAX_NEW_TOKENS,
                               expected=case.expected, answer=answer, tokens=stats.tokens,
                               seconds=elapsed, passes=stats.forward_passes,
                               nodes=stats.total_tree_nodes, verify_iters=stats.verify_iters,
                               draft_k=stats.total_draft_k, accepted=stats.total_accepted,
                               peak_bytes=mx.get_peak_memory(),
                               finish_reason=stats.finish_reason,
                               **score_answer(answer, case.expected, stats.finish_reason))
                    results[name].append(row)
                    print(json.dumps(row), file=stream, flush=True)
    for name, rows in results.items():
        elapsed = sum(r["seconds"] for r in rows)
        tokens = sum(r["tokens"] for r in rows)
        print(name, dict(n=len(rows), seconds=round(elapsed, 3), tps=round(tokens/elapsed, 2),
                         median=round(median(r["seconds"] for r in rows), 3),
                         correct=sum(r["correct"] is True for r in rows),
                         capped=sum(r["correct"] is None for r in rows),
                         identical=sum(a["answer"] == b["answer"]
                                       for a, b in zip(results[names[0]], rows))))
    return results


def smoke_cases():
    from types import SimpleNamespace
    from benchmark_mac import CASES
    from benchmark_quality import FINAL_NUMBER_SUFFIX
    return [SimpleNamespace(input=p + FINAL_NUMBER_SUFFIX, expected=e) for p, e in CASES]
