"""Split warm wall time into MLX evaluation, model calls and sampler overhead."""
import argparse
from functools import wraps
import json
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

import mlx.core as mx

from benchmark_apple_speed import build, suite
from benchmark_mac_tuning import measure


def timed(fn, totals):
    @wraps(fn)
    def wrapped(*args, **kwargs):
        start = perf_counter_ns()
        result = fn(*args, **kwargs)
        totals[fn.__name__] += perf_counter_ns() - start
        return result
    return wrapped


def run(path):
    engine = build("selected")["adaln075"]
    cases = suite("selected")
    measure(engine, cases[0], 42, 128)
    totals = {}
    with (path.open("x") as stream,
          patch.object(engine, "forward_block", timed(engine.forward_block, totals)),
          patch.object(engine, "extend_cache", timed(engine.extend_cache, totals)),
          patch.object(mx, "eval", timed(mx.eval, totals))):
        for i, case in enumerate(cases):
            totals.update(eval=0, forward_block=0, extend_cache=0)
            row = measure(engine, case, 42, 128)
            result = dict(case=i, seconds=row["seconds"], tokens=row["tokens"],
                          **{k: v / 1e9 for k, v in totals.items()})
            print(json.dumps(result), file=stream, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.output)
