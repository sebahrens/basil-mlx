"""Check a candidate against examples visible in its rendered prompt."""

from __future__ import annotations

import ast
import doctest
import re

from quality_humaneval import _candidate_source, public_examples
from quality_mbpp import _prediction
from quality_sandbox import run_python


_SANDBOX_STATUS = {
    "passed": "passed",
    "test_failure": "failed",
    "timeout": "timeout",
    "resource_limit": "failed",
    "infrastructure_error": "infrastructure_error",
}


def _calls_api(node, names):
    return any(
        isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id in names
        for call in ast.walk(node)
    )


def _checks_examples(pairs, names):
    checks = []
    for code, expected in pairs:
        try:
            tree = ast.parse(code)
        except SyntaxError:
            continue
        assertion = len(tree.body) == 1 and isinstance(tree.body[0], ast.Assert)
        if not _calls_api(tree, names) or not (assertion or expected and not expected.startswith("Traceback")):
            continue
        if len(tree.body) == 1 and isinstance(tree.body[0], ast.Expr):
            expression = tree.body[0].value
            if isinstance(expression, ast.Call) and isinstance(expression.func, ast.Name) and expression.func.id in names:
                try:
                    value = ast.literal_eval(expected)
                except (SyntaxError, ValueError):
                    pass
                else:
                    checks.append((f"assert ({ast.unparse(expression)}) == {value!r}\n", ""))
                    continue
        checks.append((code, expected))
    return checks


def _human(prompt, answer):
    _, opening, body = prompt.partition("\n```python\n")
    starter, closing, tail = body.rpartition("\n```")
    if not opening or not closing or tail.strip():
        return None, [], []
    try:
        declarations = ast.parse(starter).body
    except SyntaxError:
        return None, [], []
    if not declarations or not isinstance(declarations[-1], ast.FunctionDef):
        return None, [], []
    names = {declarations[-1].name}
    examples = _checks_examples(public_examples(starter), names)
    return _candidate_source(starter, answer, declarations) if examples else None, examples, []


def _mbpp(prompt, answer):
    task, separator, instruction = prompt.rpartition("\n\n")
    api = re.fullmatch(
        r"Define (`[A-Za-z_]\w*`(?:, `[A-Za-z_]\w*`)*)\. Return only Python code\.",
        instruction,
    )
    if not separator or api is None:
        return None, [], []
    names = set(re.findall(r"`([^`]+)`", api[1]))
    try:
        pairs = [(item.source, item.want) for item in doctest.DocTestParser().get_examples(task)]
    except ValueError:
        pairs = []
    examples = _checks_examples(pairs, names)
    assertions = []
    for line in task.splitlines():
        statement = line.strip()
        if not statement.startswith("assert "):
            continue
        try:
            tree = ast.parse(statement)
        except SyntaxError:
            continue
        if len(tree.body) == 1 and isinstance(tree.body[0], ast.Assert) and _calls_api(tree, names):
            assertions.append(statement)
    return _prediction(answer) if examples or assertions else None, examples, assertions


def _script(source, examples, assertions):
    assertions_source = "\n".join(assertions)
    return (
        "import doctest\n"
        "namespace = {'__name__': '__main__'}\n"
        f"program = compile({source!r}, '<candidate>', 'exec', dont_inherit=True, optimize=0)\n"
        f"checks = compile({assertions_source!r}, '<public assertions>', 'exec', optimize=0)\n"
        f"examples = [doctest.Example(code, want) for code, want in {examples!r}]\n"
        "test = doctest.DocTest(examples, namespace, 'public examples', None, None, None)\n"
        "execute = exec\n"
        "execute(program, namespace)\n"
        "execute(checks, namespace)\n"
        "test.globs.update(namespace)\n"
        "result = doctest.DocTestRunner().run(test, out=lambda _: None)\n"
        "if result.failed or result.attempted != len(examples):\n"
        "    raise AssertionError('Public examples did not pass')\n"
    )


def verify(suite: str, prompt: str, answer: str) -> dict:
    """Run executable prompt examples without loading benchmark cases or labels."""
    if not all(isinstance(value, str) for value in (suite, prompt, answer)):
        raise TypeError("suite, prompt, and answer must be strings")
    prepare = {"humaneval": _human, "mbpp": _mbpp}.get(suite)
    source, examples, assertions = prepare(prompt, answer) if prepare else (None, [], [])
    evidence = {"source": "prompt", "checks": len(examples) + len(assertions)}
    if not evidence["checks"]:
        return {"status": "insufficient_evidence", "evidence": evidence}
    if source is None:
        return {"status": "failed", "evidence": {**evidence, "detail": "Invalid Python completion"}}
    result = run_python(_script(source, examples, assertions))
    return {
        "status": _SANDBOX_STATUS[result.status],
        "evidence": {**evidence, "sandbox_status": result.status, "detail": result.detail},
    }
