"""Synchronized single-request MLX measurements for paired quality trials."""
from time import perf_counter

import mlx.core as mx
import torch

from basil_infer import samplers
from reasoning_text import extract_answer


def split_counts(tokens, ids, think):
    """Count delimiters as reasoning work, including unfinished reasoning."""
    if not think:
        return 0, len(tokens)
    end = ids["think_end"]
    boundary = tokens.index(end) + 1 if end in tokens else len(tokens)
    return boundary, len(tokens) - boundary


def measure(engine, prompt, *, budget, think, seed, mode="gated_of"):
    if budget <= 0:
        raise ValueError("budget must be positive")
    inf = engine.inf
    full = inf.tokenizer.generation_prompt(inf.tokenizer.prompt_ids(prompt), think, inf.align_block)
    if len(full) + budget > inf.seq_len:
        raise ValueError("prompt and budget exceed context, refusing silent truncation")
    kind, options = samplers.DECODE_PRESETS[mode]
    decoder = {"gated_of": samplers.generate_gated_orderfree,
               "eb_ssd": samplers.generate_eb_ssd}[kind]
    torch.manual_seed(seed)
    mx.random.seed(seed)
    mx.synchronize()
    mx.reset_peak_memory()
    start = perf_counter()
    tokens, stats = decoder(engine, full, max_new_tokens=budget, **options)
    mx.synchronize()
    elapsed = perf_counter() - start
    peak = mx.get_peak_memory()
    reasoning, final = split_counts(tokens, inf.tokenizer.ids, think)
    answer = extract_answer(inf.decode(tokens), think=think)
    from basil_mlx import REVISION
    revision = getattr(getattr(engine, "checkpoint", None), "revision", REVISION)
    return dict(revision=revision, answer=answer, seed=seed, mode=mode, think=think, budget=budget,
                prompt_tokens=len(full), reasoning_tokens=reasoning, answer_tokens=final,
                tokens=len(tokens), finish_reason=stats.finish_reason, seconds=elapsed,
                peak_bytes=peak, passes=stats.forward_passes, nodes=stats.total_tree_nodes,
                accepted=stats.total_accepted, engine=type(engine).__name__)
