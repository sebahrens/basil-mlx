"""Format sanitized MBPP tasks and grade one completion with held-out tests."""

from __future__ import annotations

import ast
import re
from textwrap import dedent
from typing import TYPE_CHECKING
import warnings

from quality_sandbox import run_python

if TYPE_CHECKING:
    from quality_data import QualityCase


_FENCE = re.compile(
    r"^[ \t]*```[ \t]*(?:python|py)?[ \t]*\n(.*?)^[ \t]*```[ \t]*$",
    re.MULTILINE | re.DOTALL | re.IGNORECASE,
)
_FENCE_LINE = re.compile(r"^[ \t]*```", re.MULTILINE)


def _entry_points(reference: str) -> list[str]:
    # The reference supplies API names. Tests and imports stay out of prompts.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        module = ast.parse(reference)
    functions = [node for node in module.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))]
    helpers = {
        node.func.id
        for function in functions
        for node in ast.walk(function)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id != function.name
    }
    return [function.name for function in functions if function.name not in helpers]


def prompt(case: QualityCase) -> str:
    """Use the task text, including any public examples already in that text."""
    task = case.data["prompt"].strip()
    names = _entry_points(case.data["code"])
    api = ", ".join(f"`{name}`" for name in names)
    instruction = f"Define {api}." if api else "Define the requested function."
    return f"{task}\n\n{instruction} Return only Python code."


def _prediction(answer: str) -> str | None:
    answer = answer.replace("\r\n", "\n").strip("\n")
    fences = list(_FENCE.finditer(answer))
    if fences:
        if len(fences) != 1 or len(_FENCE_LINE.findall(answer)) != 2:
            return None
        answer = fences[0][1]
    elif _FENCE_LINE.search(answer):
        return None
    return dedent(answer).strip() or None


def grade(case: QualityCase, answer: str, *, timeout_s: float = 3.0) -> dict:
    """Score one completion with the pinned sanitized test imports and tests."""
    prediction = _prediction(answer)
    tests = case.data.get("test_list")
    imports = case.data.get("test_imports")
    if (not isinstance(tests, list) or not tests
            or not all(isinstance(test, str) and test.strip() for test in tests)
            or not isinstance(imports, list)
            or not all(isinstance(statement, str) for statement in imports)):
        status = "unsupported"
    elif prediction is None:
        status = "invalid"
    else:
        # Compile separately so continuation lines or future imports in the
        # completion cannot span the setup or assertion boundaries.
        parts = (("<setup>", "\n".join(imports)), ("<completion>", prediction),
                 ("<held-out-tests>", "\n".join(tests)))
        source = (
            "programs = [compile(text, name, 'exec', dont_inherit=True, optimize=0)\n"
            f"            for name, text in {parts!r}]\n"
            "namespace = {'__name__': '__main__'}\n"
            "execute = exec\n"
            "for program in programs:\n"
            "    execute(program, namespace)\n"
        )
        result = run_python(source, timeout_s=timeout_s)
        if result.status == "passed":
            status = "correct"
        elif result.status == "infrastructure_error":
            status = "infrastructure_error"
        elif result.status == "test_failure" and result.detail in ("SyntaxError", "IndentationError", "TabError"):
            status = "invalid"
        else:
            status = "wrong"
    return {"correct": status == "correct", "status": status, "prediction": prediction}
