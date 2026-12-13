"""Select a candidate using only observed completions and answer equivalence."""

from __future__ import annotations

import ast
import importlib
import re
import textwrap


_CODE_FENCE = re.compile(r"```(?:python|py)?[ \t]*\r?\n(.*?)\r?\n[ \t]*```", re.IGNORECASE | re.DOTALL)
_MAX_CODE_CHARS = 16_384
_MAX_CODE_NODES = 2_048


def _normalize_code(answer):
    if len(answer) > _MAX_CODE_CHARS:
        return None
    source = answer.strip("\r\n")
    if fenced := _CODE_FENCE.fullmatch(source.strip()):
        source = fenced[1]
    try:
        tree = ast.parse(textwrap.dedent(source))
        if not tree.body or sum(1 for _ in ast.walk(tree)) > _MAX_CODE_NODES:
            return None
        return ast.dump(tree, include_attributes=False)
    except (SyntaxError, ValueError, RecursionError):
        return None


def vote(suite: str, candidates: list[dict]) -> dict:
    """Group completed samples and return a deterministic selection summary.

    Each eligible sample counts once, including repeated answers. Groups follow
    first appearance, and the first candidate in a unique largest group is
    selected. A tie between largest groups returns no selection. Agreement is
    the largest group's share of eligible samples, or zero when none are eligible.
    A completed singleton preserves its raw answer even if normalization fails.
    """
    if suite in ("gsm8k", "math500"):
        normalize = importlib.import_module(f"quality_{suite}").normalize
    elif suite in ("humaneval", "mbpp"):
        normalize = _normalize_code
    else:
        raise ValueError(f"unsupported voting suite {suite!r}")

    groups = {}
    for index, candidate in enumerate(candidates):
        if candidate["finish_reason"] != "stop":
            continue
        key = normalize(candidate["answer"])
        if key is not None:
            groups.setdefault(key, []).append(index)

    largest_count = max(map(len, groups.values()), default=0)
    leaders = [indices for indices in groups.values() if len(indices) == largest_count]
    eligible_count = sum(map(len, groups.values()))
    selected_index = None
    status = "abstain"
    if len(candidates) == 1 and candidates[0]["finish_reason"] == "stop":
        selected_index = 0
        status = "selected"
    elif len(leaders) == 1:
        selected_index = leaders[0][0]
        status = "selected"
    elif leaders:
        status = "tie"

    return dict(
        status=status,
        selected_index=selected_index,
        answer=candidates[selected_index]["answer"] if selected_index is not None else None,
        groups=[dict(key=key, indices=indices, count=len(indices)) for key, indices in groups.items()],
        count=len(candidates),
        eligible_count=eligible_count,
        agreement=largest_count / eligible_count if eligible_count else 0.0,
    )
