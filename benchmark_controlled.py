"""Compare Basil decoders at fixed precision and runtimes at fixed decoder settings."""

import json
import platform
import subprocess
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import mlx.core as mx
import torch

from basil_infer import X0KVCache, generate, generate_ancestral, load_basil_checkpoint
from basil_mlx import MLXEngine, REVISION
from benchmark_mac import CASES
from benchmark_quality import FINAL_NUMBER_SUFFIX, MAX_NEW_TOKENS, score_answer


CHECKPOINT = "Rhine-AI/basil-1b"
SEED = 42
ANCESTRAL_STEPS = 32


class MPSGatedEngine:
    """Run the shared gated sampler using the reference Torch model and KV cache."""

    def __init__(self, inference):
        self.inf = inference
        self.device = inference.device
        self.B_sz = inference.block_size
        self.hidden_size = inference.args.dim
        self.max_seq = inference.seq_len
        self.buckets = (1, 4, 8, 12)
        self.latent_dtype = next(inference.model.parameters()).dtype
        self.reset_cache()

    @property
    def cache_len(self):
        return self.cache.length

    def reset_cache(self):
        self.cache = X0KVCache()

    def extend_cache(self, tokens, target_len):
        if target_len <= self.cache_len:
            return 0
        self.inf.extend_x0_cache(tokens, target_len, self.cache)
        return 1

    def forward_block(self, tokens, index, alpha, latent):
        cache = self.cache
        if tokens.size(0) > 1 and cache.slots is not None:
            # All verifier rows share the same clean prefix.
            cache = X0KVCache()
            cache.length = self.cache_len
            cache.slots = [
                [tensor.expand(tokens.size(0), -1, -1, -1) for tensor in pair]
                for pair in self.cache.slots
            ]
        if self.inf.loophole:
            hidden, next_latent = self.inf.block_hidden(
                tokens, index, alpha, cache, latent=latent, return_latent=True,
            )
        else:
            hidden = self.inf.block_hidden(tokens, index, alpha, cache)
            next_latent = torch.zeros_like(hidden)
        logits = self.inf.logits(hidden).float()
        logp = torch.log_softmax(logits, dim=-1)
        probs = logp.exp()
        return logits.argmax(dim=-1), probs.amax(dim=-1), -(probs * logp).sum(dim=-1), next_latent


def run_cases(inference, sample, sync, seed_rng, metadata, cases):
    seed_rng(SEED)
    sample(inference.build_prompt("What is 1 plus 1?", MAX_NEW_TOKENS, think=False))
    sync()

    for prompt, expected, exact_input, prompt_ids in cases:
        assert inference.build_prompt(exact_input, MAX_NEW_TOKENS, think=False) == prompt_ids
        seed_rng(SEED)
        sync()
        start = perf_counter()
        answer, stats = sample(prompt_ids)
        sync()
        elapsed = perf_counter() - start
        row = dict(
            metadata, seed=SEED, prompt=prompt, expected=expected, input=exact_input, input_ids=prompt_ids,
            answer=answer, finish_reason=stats.finish_reason, seconds=elapsed, tokens=stats.tokens,
            passes=stats.forward_passes, max_new_tokens=MAX_NEW_TOKENS, think=False,
        )
        row.update(score_answer(answer, expected, stats.finish_reason))
        print(json.dumps(row), flush=True)


def gated(engine, prompt_ids):
    return generate(engine, prompt_ids, mode="gated_of", max_new_tokens=MAX_NEW_TOKENS, think=False)


def main():
    metadata = dict(
        checkpoint=CHECKPOINT, revision=REVISION, macos=platform.mac_ver()[0],
        chip=subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip(),
        python=platform.python_version(), torch=version("torch"), mlx=version("mlx"),
        source_revision=subprocess.check_output(
            ["git", "-C", Path(__file__).resolve().parent, "rev-parse", "HEAD"], text=True,
        ).strip(),
        timing_scope="warm generation and output decoding, synchronized before and after",
    )

    inference = load_basil_checkpoint(CHECKPOINT, device="mps", revision=REVISION)
    cases = [
        (prompt, expected, exact_input, inference.build_prompt(exact_input, MAX_NEW_TOKENS, think=False))
        for prompt, expected in CASES
        for exact_input in (prompt + FINAL_NUMBER_SUFFIX,)
    ]

    def ancestral(prompt_ids):
        return generate_ancestral(
            inference, prompt_ids, steps_per_block=ANCESTRAL_STEPS, max_new_tokens=MAX_NEW_TOKENS, think=False,
        )

    run_cases(
        inference, ancestral, torch.mps.synchronize, torch.manual_seed,
        dict(metadata, backend="mps", precision="fp32", decoder="ancestral", steps_per_block=ANCESTRAL_STEPS),
        cases,
    )
    for precision in ("fp32", "bf16"):
        if precision == "bf16":
            rotary = inference.model.backbone.rotary_emb
            inv_freq = rotary.inv_freq
            inference.model.to(dtype=torch.bfloat16)
            rotary.inv_freq = inv_freq
        engine = MPSGatedEngine(inference)
        run_cases(
            inference, lambda ids: gated(engine, ids), torch.mps.synchronize, torch.manual_seed,
            dict(metadata, backend="mps", precision=precision, decoder="gated_of", recurrent_buffer=precision),
            cases,
        )
        del engine
    del inference
    torch.mps.empty_cache()

    mlx_engine = MLXEngine()

    def seed_mlx(seed):
        torch.manual_seed(seed)
        mx.random.seed(seed)

    run_cases(
        mlx_engine.inf, lambda ids: gated(mlx_engine, ids), mx.synchronize, seed_mlx,
        dict(metadata, backend="mlx", precision="bf16", decoder="gated_of", recurrent_buffer="bf16"),
        cases,
    )


if __name__ == "__main__":
    main()
