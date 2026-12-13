"""Format HumanEval function completions and grade them in the Python sandbox."""

from __future__ import annotations

import ast
import doctest
import re
import textwrap
from typing import TYPE_CHECKING

from quality_sandbox import run_python

if TYPE_CHECKING:
    from quality_data import QualityCase


_CODE_FENCE = re.compile(r"[ \t]*```(?:python|py)?[ \t]*\r?\n(.*?)\r?\n[ \t]*```[ \t]*", re.DOTALL | re.IGNORECASE)


def prompt(case: QualityCase) -> str:
    return (
        "Complete the Python function below. Return only the indented function body, "
        "without repeating the signature.\n\n"
        f"```python\n{case.data['prompt'].rstrip()}\n```"
    )


def public_examples(starter: str) -> tuple[tuple[str, str], ...]:
    """Read only doctest examples from the public starter text."""
    examples = []
    for node in ast.parse(starter).body:
        if isinstance(node, ast.FunctionDef) and (doc := ast.get_docstring(node)):
            try:
                parsed = doctest.DocTestParser().get_examples(doc)
            except ValueError:
                # Some prompt examples are prose rather than valid doctests.
                continue
            examples.extend((example.source, example.want) for example in parsed)
    return tuple(examples)


def _candidate_source(starter: str, answer: str, declarations: list[ast.stmt]) -> str | None:
    function = declarations[-1]
    candidate = answer.strip("\r\n")
    if fenced := _CODE_FENCE.fullmatch(candidate):
        candidate = fenced[1]
    if not candidate.strip():
        return None

    dedented = textwrap.dedent(candidate)
    try:
        definitions = ast.parse(dedented).body
    except SyntaxError:
        definitions = []
    if definitions and isinstance(definitions[0], ast.FunctionDef) and definitions[0].name == function.name:
        wrapper = definitions[0]
        if len(definitions) != 1 or wrapper.decorator_list or ast.dump(wrapper.args) != ast.dump(function.args):
            return None
        candidate = "\n".join(ast.unparse(statement) for statement in wrapper.body)
        dedented = candidate

    starter = starter.rstrip("\n") + "\n"
    indent = " " * function.body[0].col_offset
    for completion in (candidate, textwrap.indent(dedented, indent)):
        source = starter + completion.rstrip() + "\n"
        try:
            completed = ast.parse(source).body
        except SyntaxError:
            continue
        if (
            len(completed) == len(declarations)
            and isinstance(completed[-1], ast.FunctionDef)
            and len(completed[-1].body) > len(function.body)
        ):
            return source
    return None


def grade(case: QualityCase, answer: str, *, timeout_s: float = 3.0) -> dict:
    starter = case.data["prompt"]
    entry_point = case.data["entry_point"]
    tests = case.data["test"]
    try:
        declarations = ast.parse(starter).body
        function = declarations[-1]
        ast.parse(tests)
    except (IndexError, SyntaxError):
        function = None
    if not isinstance(function, ast.FunctionDef) or function.name != entry_point:
        return {"correct": False, "status": "unsupported", "prediction": None}

    source = _candidate_source(starter, answer, declarations)
    if source is None:
        return {"correct": False, "status": "invalid", "prediction": None}

    result = run_python(f"{source}\n{tests}\ncheck({entry_point})\n", timeout_s=timeout_s)
    if result.status == "passed":
        status = "correct"
    elif result.status == "infrastructure_error":
        status = "infrastructure_error"
    else:
        status = "wrong"
    return {
        "correct": status == "correct",
        "status": status,
        "prediction": source,
        "sandbox_status": result.status,
        "sandbox_detail": result.detail,
    }
