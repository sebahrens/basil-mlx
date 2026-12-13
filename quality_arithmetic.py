"""Verify explicit arithmetic equalities without running generated code.

The accepted arithmetic is decimal and integer literals, unary signs,
parentheses, +, -, *, /, and bounded integer powers (**). Slash fractions
are exact. Claims can occupy their own lines or appear inside explicit
LaTeX math delimiters or GSM8K calculator delimiters.
"""

from __future__ import annotations

import ast
import operator
import re
from fractions import Fraction


_MAX_TEXT = 16_384
_MAX_CLAIMS = 32
_MAX_EXPRESSION = 256
_MAX_NODES = 64
_MAX_DEPTH = 16
_MAX_BITS = 512
_MAX_POWER = 16
_LITERAL = re.compile(r"(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)")
_MATH = re.compile(
    r"\\\[(.*?)\\\]|\\\((.*?)\\\)|\$\$(.*?)\$\$|"
    r"(?<![\w$])\$([^$\n]+)\$(?!\d)|<<(.*?)>>", re.DOTALL,
)
_OPERATORS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}
_SYMBOLS = str.maketrans({"×": "*", "÷": "/", "−": "-"})


def _bounded(result: Fraction) -> Fraction:
    if max(result.numerator.bit_length(), result.denominator.bit_length()) > _MAX_BITS:
        raise ValueError("numeric_limit")
    return result


def _value(node: ast.AST, source: str, depth: int = 0) -> Fraction:
    if depth > _MAX_DEPTH:
        raise ValueError("complexity_limit")
    if isinstance(node, ast.Constant):
        literal = ast.get_source_segment(source, node)
        if literal is None or not _LITERAL.fullmatch(literal):
            raise ValueError("unsupported_literal")
        return _bounded(Fraction(literal))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        operand = _value(node.operand, source, depth + 1)
        return -operand if isinstance(node.op, ast.USub) else operand
    if not isinstance(node, ast.BinOp):
        raise ValueError("unsupported_expression")

    op = type(node.op)
    if op not in _OPERATORS and op is not ast.Pow:
        raise ValueError("unsupported_operator")
    left = _value(node.left, source, depth + 1)
    right = _value(node.right, source, depth + 1)
    if op is ast.Pow:
        if right.denominator != 1 or abs(right.numerator) > _MAX_POWER:
            raise ValueError("power_limit")
        return _bounded(left ** right.numerator)
    return _bounded(_OPERATORS[op](left, right))


def _evaluate(source: str) -> Fraction:
    source = source.strip().translate(_SYMBOLS)
    for symbol, replacement in ((r"\times", "*"), (r"\cdot", "*"), (r"\div", "/")):
        source = source.replace(symbol, replacement)
    if not source:
        raise ValueError("missing_expression")
    if "#" in source:
        raise ValueError("unsupported_expression")
    if len(source) > _MAX_EXPRESSION:
        raise ValueError("complexity_limit")
    # Parse a tree. Only explicitly supported nodes and operators are evaluated.
    body = ast.parse(source).body
    if len(body) != 1 or not isinstance(body[0], ast.Expr):
        raise ValueError("unsupported_expression")
    expression = body[0].value
    if sum(1 for _ in ast.walk(expression)) > _MAX_NODES:
        raise ValueError("complexity_limit")
    return _value(expression, source)


def _claim_ranges(text: str):
    """Yield claims with positions, excluding math spans from the line scan."""
    masked = list(text)
    for match in _MATH.finditer(text):
        content = next(group for group in match.groups() if group is not None)
        if "=" in content:
            yield match.start(), content.strip()
        for index in range(match.start(), match.end()):
            if masked[index] != "\n":
                masked[index] = " "
    offset = 0
    for line in "".join(masked).splitlines(keepends=True):
        if "=" in line:
            yield offset, line.strip().removesuffix(".")
        offset += len(line)


def _verify_claim(claim: str) -> dict:
    parts = claim.split("=")
    if len(parts) > _MAX_NODES:
        return {"claim": claim, "status": "unverifiable", "reason": "complexity_limit"}
    try:
        values = [_evaluate(part) for part in parts]
    except SyntaxError:
        return {"claim": claim, "status": "unverifiable", "reason": "invalid_syntax"}
    except ZeroDivisionError:
        return {"claim": claim, "status": "unverifiable", "reason": "division_by_zero"}
    except ValueError as error:
        return {"claim": claim, "status": "unverifiable", "reason": str(error)}

    status = "verified" if all(value == values[0] for value in values) else "contradiction"
    return {"claim": claim, "status": status, "values": [str(value) for value in values]}


def verify(text: str) -> dict:
    """Return claim-level evidence and the overall status of explicit equalities.

    A false equality establishes contradiction. Verification requires at least
    one equality and a supported, true result for every detected claim.
    """
    if len(text) > _MAX_TEXT:
        return {"status": "unverifiable", "evidence": [{"reason": "text_limit"}]}
    claims = sorted(_claim_ranges(text))
    if len(claims) > _MAX_CLAIMS:
        return {"status": "unverifiable", "evidence": [{"reason": "claim_limit"}]}

    evidence = [_verify_claim(claim) for _, claim in claims]
    statuses = {item["status"] for item in evidence}
    if "contradiction" in statuses:
        status = "contradiction"
    elif statuses == {"verified"}:
        status = "verified"
    else:
        status = "unverifiable"
    return {"status": status, "evidence": evidence}
