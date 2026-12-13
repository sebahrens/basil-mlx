"""Select among completed candidates with prompt-only verification and votes."""

from __future__ import annotations

from importlib import import_module
from time import perf_counter

import quality_arithmetic
import quality_public
from quality_vote import vote


_MATH = {"gsm8k", "math500"}
_CODE = {"humaneval", "mbpp"}
_POSITIVE = {"verified", "passed"}
_VETO = {"contradiction", "failed", "not_checked"}
_UNAVAILABLE = {"timeout", "infrastructure_error"}
_PROVENANCE = (
    "candidate_id", "id", "seed", "prefix_seed", "mode", "think", "budget",
    "effective_budget", "checkpoint", "revision", "engine", "finish_reason",
    "stop_reason", "prompt_tokens", "tokens", "reasoning_tokens", "answer_tokens",
    "passes", "nodes", "accepted", "seconds", "candidate_seconds", "peak_bytes",
    "batch_size", "batch_index", "batch_passes", "forced_terminator_at",
)


def _check(suite, prompt, candidate):
    if candidate["finish_reason"] != "stop" or not candidate["answer"].strip():
        return dict(status="not_checked", evidence={"reason": "incomplete_or_empty"}, seconds=0.0)

    start = perf_counter()
    if suite in _CODE:
        observed = quality_public.verify(suite, prompt, candidate["answer"])
        verifier = "public_examples"
    else:
        observed = quality_arithmetic.verify(candidate.get("text") or candidate["answer"])
        verifier = "arithmetic"
        if observed["status"] == "verified":
            answer = import_module(f"quality_{suite}").normalize(candidate["answer"])
            final_value = observed["evidence"][-1]["values"][-1]
            observed["answer_binding"] = {"normalized_answer": answer, "final_equality_value": final_value}
            if answer != final_value:
                observed["status"] = "unverifiable"
                observed["reason"] = "unparseable_answer" if answer is None else "final_equality_mismatch"
    return {**observed, "verifier": verifier, "seconds": perf_counter() - start}


def rank(suite: str, prompt: str, candidates: list[dict]) -> dict:
    """Select from verified candidates first and use rejection-aware voting as fallback.

    Public examples check observable behavior, and arithmetic checks only the
    candidate's explicit claims. Arithmetic promotion requires the final verified
    equality to match the normalized answer exactly. A failed public example or
    contradicted equality excludes that candidate. With no positive evidence, vote among the remaining
    completions. If execution timed out or was unavailable, require at least two
    matching votes and a strict majority of the fallback pool. Preserve vote ties
    and abstentions. Optional candidate `text` supplies the raw math completion.
    """
    if suite not in _MATH | _CODE:
        raise ValueError(f"unsupported ranking suite {suite!r}")
    if not isinstance(prompt, str):
        raise TypeError("prompt must be a string")

    entries = [
        dict(index=index, answer=candidate["answer"], verification=_check(suite, prompt, candidate),
             provenance={key: candidate[key] for key in _PROVENANCE if key in candidate})
        for index, candidate in enumerate(candidates)
    ]
    statuses = [entry["verification"]["status"] for entry in entries]
    verified = [index for index, status in enumerate(statuses) if status in _POSITIVE]
    pool = verified or [index for index, status in enumerate(statuses) if status not in _VETO]
    choice = vote(suite, [
        {"answer": candidates[index]["answer"], "finish_reason": candidates[index]["finish_reason"]}
        for index in pool
    ])
    groups = [
        {**group, "indices": [pool[index] for index in group["indices"]]}
        for group in choice["groups"]
    ]

    reason = "verified_vote" if verified else "fallback_vote"
    selected = choice["selected_index"]
    status = choice["status"]
    if not pool:
        reason = "no_eligible_candidate"
    elif not verified and _UNAVAILABLE.intersection(statuses) and selected is not None:
        support = max((group["count"] for group in groups), default=0)
        if support < 2 or 2 * support <= len(pool):
            status, selected, reason = "abstain", None, "inconclusive_public_examples"

    selected_index = pool[selected] if selected is not None else None
    verification_seconds = sum((entry["verification"]["seconds"] for entry in entries), 0.0)
    return dict(
        status=status, reason=reason, selected_index=selected_index,
        answer=candidates[selected_index]["answer"] if selected_index is not None else None,
        count=len(candidates), considered_indices=pool, groups=groups,
        eligible_count=choice["eligible_count"], agreement=choice["agreement"],
        candidates=entries, verification_seconds=verification_seconds,
        cost={
            "tokens": sum(candidate.get("tokens", 0) for candidate in candidates),
            "peak_bytes": max((candidate["peak_bytes"] for candidate in candidates
                               if candidate.get("peak_bytes") is not None), default=None),
            "verification_seconds": verification_seconds,
        },
    )
