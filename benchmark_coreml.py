"""Paired Apple Silicon placement and speed probe. Model conversion is outside timing."""
import argparse
import json
from pathlib import Path

from basil_mlx import configure_gated, make_engine
from benchmark_mac_tuning import measure, summarize
from benchmark_quality import BASE_CASES, score_answer

ARMS = ("fast", "coreml", "ane-prefill", "device", "ane-draft")


def run(output):
    variants = {}
    for name in ARMS:
        engine = make_engine("fast" if name == "device" else name)
        if name == "device":
            configure_gated(engine, device_sampler=True)
            engine.buckets = (2,)
        else:
            configure_gated(engine, draft_cap=1)
        variants[name] = engine
        measure(engine, BASE_CASES[0], 42, 32)
    plan = variants["coreml"].placement_report()
    # Keep device preferences, not the complete per-operation graph.
    for model in plan["models"].values():
        del model["operations"]
    with output.with_suffix(".plan.json").open("x") as stream:
        json.dump(plan, stream, indent=2)
    rows = []
    with output.open("x") as stream:
        for i, case in enumerate(BASE_CASES):
            for name in ARMS[i % len(ARMS):] + ARMS[:i % len(ARMS)]:
                row = measure(variants[name], case, 42, 64)
                row.update(variant=name, case=i, budget=64)
                # MLX allocator and host transfer estimates don't cover Core ML.
                for key in ("host_bytes", "host_reads", "token_reads", "decision_reads"):
                    row.pop(key, None)
                print(json.dumps(row), file=stream, flush=True)
                rows.append(row)
    return rows


def run_prompt(output):
    engine = make_engine("ane-prompt")
    configure_gated(engine, draft_cap=1)
    measure(engine, BASE_CASES[0], 42, 32)
    rows = []
    with output.open("x") as stream:
        for i, case in enumerate(BASE_CASES):
            row = measure(engine, case, 42, 64)
            row.update(variant="ane-prompt", case=i, budget=64)
            row.pop("host_bytes", None)
            print(json.dumps(row), file=stream, flush=True)
            rows.append(row)
    return rows


def validate(rows):
    arms = ARMS + (("ane-prompt",) if any(r["variant"] == "ane-prompt" for r in rows) else ())
    expected = {(v, i) for v in arms for i in range(len(BASE_CASES))}
    if len(rows) != len(expected) or {(r["variant"], r["case"]) for r in rows} != expected:
        raise ValueError("invalid Core ML matrix")
    for row in rows:
        case = BASE_CASES[row["case"]]
        score = score_answer(row["answer"], case.expected, row["finish_reason"])
        if (row["budget"] != 64 or row["seed"] != 42 or row["seconds"] <= 0
                or row["expected"] != case.expected or row["prompt_tokens"] < 32
                or any(row[k] != v for k, v in score.items())
                or (row["variant"] in ("ane-draft", "ane-prompt") and not row["ane_calls"])):
            raise ValueError("invalid Core ML request")
    summarize(rows)
    device = {row["case"]: row["answer"] for row in rows if row["variant"] == "device"}
    for name in arms[4:]:
        draft = [row for row in rows if row["variant"] == name]
        print(name, dict(matches_device=sum(r["answer"] == device[r["case"]] for r in draft),
                                    accepted=sum(r["ane_accepted"] for r in draft),
                                    proposed=sum(r["ane_drafted"] for r in draft),
                                    wait_s=sum(r["ane_wait_s"] for r in draft)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--prompt-arm", type=Path, help="Additional prompt-aware records")
    args = parser.parse_args()
    if args.verify or args.prompt_arm:
        records = list(map(json.loads, args.output.read_text().splitlines()))
    else:
        records = run(args.output)
    if args.prompt_arm:
        records.extend(list(map(json.loads, args.prompt_arm.read_text().splitlines()))
                       if args.verify else run_prompt(args.prompt_arm))
    validate(records)
