"""Measure synchronized packed against serial candidates on the pinned MLX model."""
import argparse
import json
from pathlib import Path

from quality_batch import BatchEngine, measure_batch


def summarize(rows, seconds, peak):
    tokens = sum(row["tokens"] for row in rows)
    answer_tokens = sum(row["answer_tokens"] for row in rows)
    completed = sum(row["finish_reason"] == "stop" for row in rows)
    return dict(seconds=seconds, peak_bytes=peak, tokens=tokens, answer_tokens=answer_tokens,
                tokens_per_second=tokens / seconds, useful_tokens_per_second=answer_tokens / seconds,
                completed=completed, candidates=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("quality_batch_results.jsonl"))
    parser.add_argument("--budget", type=int, default=48)
    args = parser.parse_args()
    engine = BatchEngine()
    prompt = "What is 2 + 2? Give only the final number."
    seeds = (17, 18, 19, 20)
    with args.output.open("w") as output:
        for count in (1, 2, 4):
            selected = seeds[:count]
            measure_batch(engine, prompt, seeds=selected, budget=8, think=False)
            for seed in selected:
                measure_batch(engine, prompt, seeds=[seed], budget=8, think=False)
            variants = {}
            order = ("serial", "batched") if count != 2 else ("batched", "serial")
            for name in order:
                if name == "serial":
                    rows = [measure_batch(engine, prompt, seeds=[seed], budget=args.budget,
                                          think=False)[0] for seed in selected]
                    seconds = sum(row["seconds"] for row in rows)
                else:
                    rows = measure_batch(engine, prompt, seeds=selected, budget=args.budget, think=False)
                    seconds = rows[0]["seconds"]
                variants[name] = summarize(rows, seconds, max(row["peak_bytes"] for row in rows))
            paired = zip(variants["serial"]["candidates"], variants["batched"]["candidates"], strict=True)
            agreement = sum((a["answer"], a["finish_reason"]) == (b["answer"], b["finish_reason"])
                            for a, b in paired)
            record = dict(prompt=prompt, batch_size=count, order=order,
                          identical_answers_and_finish=agreement, **variants)
            print(json.dumps(record), file=output, flush=True)
            print(count, {k: {f: v for f, v in row.items() if f != "candidates"}
                          for k, row in variants.items()}, agreement, flush=True)

    alone = measure_batch(engine, prompt, seeds=(17, 18), budget=args.budget, think=False)[0]
    changed_neighbor = measure_batch(engine, prompt, seeds=(17, 19), budget=args.budget, think=False)[0]
    stable_fields = ("answer", "tokens", "finish_reason", "nodes", "accepted")
    if any(alone[key] != changed_neighbor[key] for key in stable_fields):
        raise AssertionError("changing a peer seed affected the first candidate's generation")


if __name__ == "__main__":
    main()
