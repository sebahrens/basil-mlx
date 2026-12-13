"""Evaluate stopping once all valid positions through EOS are frozen.

Run from the checkout with PYTHONPATH=src in the Apple environment. Use
--verify-only to run scripted CPU cases without MLX or the checkpoint.
"""

import argparse
from functools import partial
import json
import platform
from importlib.metadata import version
from time import perf_counter
from types import SimpleNamespace

import torch

from basil_infer import samplers


class ScriptedEngine:
    device = torch.device("cpu")
    B_sz = max_seq = 8
    hidden_size = 1
    buckets = (1, 2)

    def __init__(self, ranking, stops, reject=None):
        self.inf = SimpleNamespace(
            vocab_size=32, device=self.device, pad_id=2, stop_id=2,
            noise=SimpleNamespace(alpha_t=lambda schedule: schedule),
        )
        self.scores = torch.empty(self.B_sz)
        self.scores[list(ranking)] = torch.linspace(0.9, 0.2, self.B_sz)
        self.tokens = torch.arange(10, 10 + self.B_sz)
        self.tokens[list(stops)] = self.inf.stop_id
        self.reject = reject

    def reset_cache(self):
        self.cache_len = self.calls = 0

    def forward_block(self, tokens, index, alpha, latent):
        rows = len(tokens)
        prediction = self.tokens.expand(rows, -1).clone()
        if self.reject is not None and self.calls == 0:
            prediction[:, self.reject] = self.inf.stop_id
        self.calls += 1
        return (
            prediction, self.scores.expand(rows, -1), torch.ones(rows, self.B_sz),
            torch.zeros(rows, self.B_sz, self.hidden_size),
        )


def verify(candidate):
    checks = [
        # The highest-scoring position is EOS, so no verifier pass is necessary.
        ("free commit", range(8), (0,), None, [], 8, []),
        # Position 4 freezes first with EOS. Position 3 later freezes as EOS,
        # and a draft finally commits position 1 to finish the prefix. Positions
        # 0 and 7 are outside the generation range and contain EOS as well.
        ("out of order, multiple stops, partial block", (4, 2, 3, 0, 1, 5, 6, 7),
         (3, 4), None, [2], 6, [11, 12]),
        # A draft guesses EOS at position 1, but the verifier corrects that
        # position before the sampler reaches the real stop at position 4.
        ("rejected EOS draft", range(8), (4,), 1, [], 8, [10, 11, 12, 13]),
    ]
    for name, ranking, stops, reject, prompt, budget, expected in checks:
        results = []
        for sample in (samplers.generate_gated_orderfree, candidate):
            torch.manual_seed(0)
            engine = ScriptedEngine(ranking, stops, reject)
            tokens, stats = sample(engine, prompt, max_new_tokens=budget, k_min=1, k_max=1)
            assert tokens == expected and stats.finish_reason == "stop", (name, tokens)
            results.append(stats.forward_passes)
        assert results[0] > results[1], (name, results)
        print(json.dumps({"check": name, "baseline_passes": results[0], "early_passes": results[1]}))


def benchmark(candidate, repeats):
    import mlx.core as mx

    from basil_mlx import MLXEngine, REVISION
    from benchmark_mac import CASES
    from benchmark_quality import FINAL_NUMBER_SUFFIX, MAX_NEW_TOKENS, score_answer

    print(json.dumps(dict(
        checkpoint="Rhine-AI/basil-1b", revision=REVISION, mlx=version("mlx"),
        torch=torch.__version__, python=platform.python_version(), max_new_tokens=MAX_NEW_TOKENS,
    )), flush=True)
    engine = MLXEngine()
    _, options = samplers.DECODE_PRESETS["gated_of"]
    samplers.generate_gated_orderfree(engine, engine.inf.build_prompt("What is 1 + 1?", 32),
                                     max_new_tokens=32, **options)
    totals = {name: {"seconds": 0.0, "passes": 0, "correct": 0} for name in ("baseline", "early")}
    variants = (("baseline", samplers.generate_gated_orderfree), ("early", candidate))

    for repeat in range(repeats):
        seed = 42 + repeat
        for index, (prompt, expected) in enumerate(CASES):
            prompt_ids = engine.inf.build_prompt(prompt + FINAL_NUMBER_SUFFIX, MAX_NEW_TOKENS, think=False)
            results = {}
            order = variants if (repeat + index) % 2 == 0 else variants[::-1]
            for name, sample in order:
                torch.manual_seed(seed)
                mx.random.seed(seed)
                mx.synchronize()
                started = perf_counter()
                tokens, stats = sample(engine, prompt_ids, max_new_tokens=MAX_NEW_TOKENS, **options)
                mx.synchronize()
                elapsed = perf_counter() - started
                answer = engine.inf.decode(tokens, skip_special_tokens=False)
                scored = score_answer(answer, expected, stats.finish_reason)
                results[name] = (tokens, stats.finish_reason)
                totals[name]["seconds"] += elapsed
                totals[name]["passes"] += stats.forward_passes
                totals[name]["correct"] += int(scored["correct"] is True)
                print(json.dumps(dict(
                    variant=name, seed=seed, prompt=prompt, expected=expected, answer=answer, tokens=stats.tokens,
                    passes=stats.forward_passes, seconds=elapsed, finish_reason=stats.finish_reason,
                    **scored,
                )), flush=True)
            assert results["baseline"] == results["early"], (prompt, seed)

    print(json.dumps({"requests": repeats * len(CASES), **totals}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--repeats", type=int, default=2)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    candidate = partial(samplers.generate_gated_orderfree, early_stop=True)
    verify(candidate)
    if not args.verify_only:
        benchmark(candidate, args.repeats)
