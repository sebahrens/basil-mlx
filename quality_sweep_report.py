"""Validate the fixed sweep and emit a paired prompt bootstrap report."""
import json

import numpy as np

from quality_sweep import CAPS, EXPANDED_CASES, OUT


def report():
    rows = [json.loads(line) for line in OUT.read_text().splitlines()]
    arms = {(r["case"], r["seed"], r["think"], r["budget"]): r for r in rows}
    assert len(rows) == len(arms) == len(EXPANDED_CASES)*4*len(CAPS)
    rng = np.random.default_rng(42)
    n = len(EXPANDED_CASES)
    indices = rng.integers(n, size=(10000, n))
    print("## Paired budget sweep\n")
    print("Accuracy counts caps as failures. The interval is the 95% paired bootstrap difference in percentage points versus direct 128, resampling prompts with both seeds together. Time and generated tokens are means per request.\n")
    print("|Task|Think|Cap|Correct|EOS|Tokens|Seconds|Delta (95% CI)|")
    print("|---|---|---:|---:|---:|---:|---:|---:|")
    for task in ["all", *sorted({c.task for c in EXPANDED_CASES})]:
        for cap in CAPS:
            for think in (False, True):
                group, delta = [], []
                for i, c in enumerate(EXPANDED_CASES):
                    if task not in ("all", c.task):
                        continue
                    diffs = []
                    for seed in (42, 43):
                        r = arms[i, seed, think, cap]
                        assert r["input"] == c.input and r["expected"] == c.expected
                        assert r["tokens"] == r["reasoning_tokens"] + r["answer_tokens"] <= cap
                        if cap != r["measured_cap"]:
                            assert r["measured_cap"] < cap and r["finish_reason"] == "stop"
                            assert dict(arms[i, seed, think, r["measured_cap"]], budget=cap) == r
                        group.append(r)
                        diffs.append(int(bool(r["correct"]))-int(bool(arms[i, seed, False, 128]["correct"])))
                    delta.append(np.mean(diffs)*100)
                interval = ""
                if task == "all":
                    low, high = np.percentile(np.array(delta)[indices].mean(axis=1), [2.5,97.5])
                    interval = f"{np.mean(delta):+.1f} [{low:.1f}, {high:.1f}]"
                def mean(key):
                    return np.mean([r[key] for r in group])
                print(f"|{task}|{think}|{cap}|{sum(bool(r['correct']) for r in group)}/{len(group)}|"
                      f"{sum(r['finish_reason']=='stop' for r in group)}|{mean('tokens'):.1f}|{mean('seconds'):.3f}|{interval}|")
    print(f"\n{sum(r['measured_cap']==r['budget'] for r in rows)} measured requests. Larger aligned caps reuse earlier EOS records including their timings. The engine rejects prompt truncation. No prompts were truncated.")


if __name__ == "__main__":
    report()
