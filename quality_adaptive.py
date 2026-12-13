"""Measured adaptive reasoning for the MLX gated order-free sampler."""

from dataclasses import dataclass, field
from time import perf_counter

import mlx.core as mx
import torch

from basil_infer import samplers
from quality_metrics import split_counts
from reasoning_text import extract_answer


@dataclass
class ReasoningPolicy:
    """Extend unresolved thoughts at committed block boundaries."""

    think_end: int
    cap: int
    prompt_tokens: int
    block_size: int
    initial_budget: int
    extension: int
    answer_reserve: int
    decisions: list[dict] = field(default_factory=list, init=False)
    forced_terminator_at: int | None = field(default=None, init=False)
    _reported_close: bool = field(default=False, init=False)

    def __post_init__(self):
        # Leave room for the delimiter itself in addition to the answer reserve.
        latest = self.prompt_tokens + self.cap - self.answer_reserve - 1
        self.force_boundary = latest // self.block_size * self.block_size - self.prompt_tokens
        self.next_checkpoint = self.checkpoint(self.initial_budget)

    def checkpoint(self, target):
        absolute = self.prompt_tokens + target
        boundary = ((absolute + self.block_size - 1) // self.block_size) * self.block_size
        checkpoint = min(self.cap, boundary - self.prompt_tokens)
        return min(checkpoint, self.force_boundary) if self.force_boundary > 0 else checkpoint

    def record(self, action, committed, **details):
        self.decisions.append(dict(action=action, committed=committed,
                                   remaining_cap=self.cap - committed, **details))

    def __call__(self, tokens):
        committed = len(tokens)
        if self.think_end in tokens:
            if not self._reported_close:
                self.record("thought_closed", committed, thought_close_at=tokens.index(self.think_end) + 1,
                            forced=self.forced_terminator_at is not None)
                self._reported_close = True
        elif committed == self.force_boundary:
            self.forced_terminator_at = committed + 1
            self.record("force_terminator", committed, answer_capacity=self.cap - committed - 1)
            return samplers.BlockDecision(next_prefix=(self.think_end,))
        elif committed >= self.next_checkpoint:
            self.next_checkpoint = self.checkpoint(committed + self.extension)
            self.record("extend_reasoning", committed, next_checkpoint=self.next_checkpoint)
        return samplers.BlockDecision()


def measure(engine, prompt, *, budget, think, seed, mode="gated_of",
            initial_budget=64, extension=64, answer_reserve=64):
    """Measure one request, including budget decisions and the terminator origin.

    Budget and thought-close positions include the delimiter when it is forced.
    A short request with no eligible boundary runs to its available cap or EOS.
    """
    if min(budget, initial_budget, extension, answer_reserve) < 1:
        raise ValueError("budgets, extension and answer reserve must be positive")
    kind, options = samplers.DECODE_PRESETS[mode]
    if kind != "gated_of":
        raise ValueError("adaptive measurement requires a gated order-free mode")

    inf = engine.inf
    tokenizer = inf.tokenizer
    full = tokenizer.generation_prompt(tokenizer.prompt_ids(prompt), think, inf.align_block)
    context_remaining = min(engine.max_seq, inf.seq_len) - len(full)
    cap = min(budget, context_remaining)
    if cap < 1:
        raise ValueError("prompt leaves no room for generation")

    think_end = tokenizer.ids["think_end"]
    policy = ReasoningPolicy(think_end, cap, len(full), engine.B_sz,
                             initial_budget, extension, answer_reserve)
    if think and policy.force_boundary <= 0:
        policy.record("reserve_unavailable", 0)
    torch.manual_seed(seed)
    mx.random.seed(seed)
    mx.synchronize()
    mx.reset_peak_memory()
    start = perf_counter()
    tokens, stats = samplers.generate_gated_orderfree(
        engine, full, max_new_tokens=cap, on_block=policy if think else None, **options,
    )
    mx.synchronize()
    elapsed = perf_counter() - start
    peak = mx.get_peak_memory()
    reasoning, final = split_counts(tokens, tokenizer.ids, think)
    answer = extract_answer(inf.decode(tokens), think=think)
    thought_close_at = tokens.index(think_end) + 1 if think and think_end in tokens else None
    finish_reason = stats.finish_reason
    if finish_reason == "length" and context_remaining <= budget:
        finish_reason = "context_length"

    if think and thought_close_at is None:
        stop_reason = "missing_thought_terminator"
    elif finish_reason != "stop" or not answer:
        stop_reason = "incomplete_answer"
    else:
        stop_reason = "completed"
    policy.record("stop", len(tokens), reason=stop_reason, finish_reason=finish_reason,
                  thought_close_at=thought_close_at)

    from basil_mlx import REVISION
    revision = getattr(getattr(engine, "checkpoint", None), "revision", REVISION)
    return dict(revision=revision, answer=answer, seed=seed, mode=mode, think=think, budget=budget,
                prompt_tokens=len(full), reasoning_tokens=reasoning, answer_tokens=final,
                tokens=len(tokens), finish_reason=finish_reason, seconds=elapsed, peak_bytes=peak,
                passes=stats.forward_passes, nodes=stats.total_tree_nodes,
                accepted=stats.total_accepted, engine=type(engine).__name__, effective_budget=cap,
                remaining_cap=cap - len(tokens), thought_close_at=thought_close_at,
                forced_terminator_at=policy.forced_terminator_at, stop_reason=stop_reason,
                initial_budget=initial_budget, extension=extension, answer_reserve=answer_reserve,
                decisions=policy.decisions)
