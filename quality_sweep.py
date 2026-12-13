"""Compare native reasoning budgets on the fixed 15-prompt smoke suite."""
import json
from pathlib import Path

from benchmark_quality import EXPANDED_CASES, score_answer

CAPS = (128, 384, 768, 1536, 4096)
OUT = Path("quality_sweep.jsonl")


def run():
    from fast_mlx import FastEngine
    from quality_metrics import measure

    engine = FastEngine()
    with OUT.open("x") as output:
        for index, case in enumerate(EXPANDED_CASES):
            for seed in (42, 43):
                for think in (False, True):
                    row = None
                    for budget in CAPS:
                        # Aligned budgets only change the loop limit. Once EOS
                        # is reached the trajectory and work are identical.
                        if row is None or row["finish_reason"] != "stop":
                            row = measure(engine, case.input, seed=seed, think=think, budget=budget)
                            row.update(score_answer(row["answer"], case.expected, row["finish_reason"]))
                            row.update(case=index, task=case.task, input=case.input,
                                       expected=case.expected, measured_cap=budget)
                        print(json.dumps(dict(row, budget=budget)), file=output, flush=True)
            print(index, case.task)


if __name__ == "__main__":
    run()
