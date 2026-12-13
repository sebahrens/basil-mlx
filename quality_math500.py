"""Bounded exact MATH-500 scoring.

Supports rational numbers and decimals, square roots of nonnegative rationals,
polynomials, pi, complex arithmetic, bounded trigonometric ratios, scalar equations,
unordered sets and comma lists, ordered tuples, intervals, and unions of interval
components. It also accepts common LaTeX notation, matrices, radix subscripts,
explicit units and labels.
Unsupported syntax or work limits are reported separately from malformed answers.
Trigonometric functions are sin, cos, tan and cot. Arguments may be rational
constants, rational multiples of pi, or affine expressions in a single variable
with one of those offsets. Exact special-angle evaluation covers denominators
1, 2, 3, 4 and 6 of pi. Ratios reduce structurally without general trig identities.
No expression is evaluated by Python, and equivalence never uses float tolerance.
"""

from __future__ import annotations

import re
from functools import lru_cache
from typing import TYPE_CHECKING

import sympy as sp

if TYPE_CHECKING:
    from quality_data import QualityCase


_MAX_CHARS = 512
_MAX_TOKENS = 128
_MAX_DEPTH = 16
_MAX_TERMS = 32
_MAX_DIGITS = 24
_MAX_EXPONENT = 16
_MAX_ROOT_PART = 1_000_000

_TOKEN = re.compile(r"\\[A-Za-z]+|\\[{}]|[0-9]+(?:\.[0-9]*)?|\.[0-9]+|(?:sqrt|pi|sin|cos|tan|cot)\b|[A-Za-z]|[^\s]")
_TRIG_NAMES = ("sin", "cos", "tan", "cot")
_COMMANDS = {
    r"\frac": "frac", r"\dfrac": "frac", r"\tfrac": "frac", r"\sqrt": "sqrt",
    **{f"\\{name}": name for name in _TRIG_NAMES},
    r"\pi": "pi", r"\infty": "infinity", r"\cdot": "*", r"\times": "*",
}
_LABEL = re.compile(r"[A-Za-z]+(?:[ -][A-Za-z]+)*|\([A-Z]\)")
_UNIT = re.compile(r"(?:\\(?:text|mbox)\{\s*(degrees?|cents?|inches|cm)\s*\}|\^\s*(?:\{\\circ\}|\\circ)|°)(\^[23])?$")


class Invalid(ValueError):
    """A recognized expression is malformed or contradictory."""


class Unsupported(ValueError):
    """The expression or its complexity is outside the supported grammar."""


def prompt(case: QualityCase) -> str:
    return f"{case.data['problem']}\n\nGive your final answer in a single \\boxed{{...}}."


def _bounded(expression):
    terms = sp.Add.make_args(expression)
    if len(terms) > _MAX_TERMS:
        raise Unsupported
    for term in terms:
        coefficient = term.as_coeff_Mul()[0]
        if coefficient.is_Rational and max(abs(coefficient.p), coefficient.q).bit_length() > 256:
            raise Unsupported
        if any(power.is_Rational and abs(power) > _MAX_EXPONENT for power in term.as_powers_dict().values()):
            raise Unsupported
    return expression


def _multiply(left, right):
    left_terms = sp.Add.make_args(left)
    right_terms = sp.Add.make_args(right)
    if len(left_terms) * len(right_terms) > _MAX_TERMS:
        raise Unsupported
    return _bounded(sp.Add(*(lhs * rhs for lhs in left_terms for rhs in right_terms)))


def _divide(left, right):
    if right == 0:
        raise Invalid
    if right.is_Add or right in (sp.oo, -sp.oo):
        raise Unsupported
    if any(not factor.is_number and factor.func not in (sp.sin, sp.cos)
           for factor in right.as_powers_dict()):
        raise Unsupported
    return _multiply(left, 1 / right)


def _power(base, exponent):
    if not exponent.is_Integer or abs(exponent) > _MAX_EXPONENT:
        raise Unsupported
    if base == 0 and exponent == 0:
        raise Invalid
    if exponent < 0:
        base = _divide(sp.S.One, base)
    result = sp.S.One
    for _ in range(abs(int(exponent))):
        result = _multiply(result, base)
    return result


def _trig(name, angle):
    symbols = angle.free_symbols
    if len(symbols) > 1:
        raise Unsupported
    offset = angle
    if symbols:
        symbol = next(iter(symbols))
        slope = angle.coeff(symbol)
        if not slope.is_Rational:
            raise Unsupported
        offset = angle - slope * symbol
    pi_multiple = offset / sp.pi
    if not offset.is_Rational and not pi_multiple.is_Rational:
        raise Unsupported

    # Let SymPy evaluate only small exact angles. Keep other arguments as
    # symbolic atoms so normalization never asks for a general trig expansion.
    special = not symbols and pi_multiple.is_Rational and pi_multiple.q in (1, 2, 3, 4, 6)
    sign = -1 if angle.could_extract_minus_sign() else 1
    positive = sign * angle
    if name == "sin":
        return sign * sp.sin(positive, evaluate=special)
    if name == "cos":
        return sp.cos(positive, evaluate=special)
    sine = sign * sp.sin(positive, evaluate=special)
    cosine = sp.cos(positive, evaluate=special)
    return _divide(cosine, sine) if name == "cot" else _divide(sine, cosine)


class _Parser:
    def __init__(self, text):
        self.tokens = _TOKEN.findall(text)
        self.index = 0
        if len(self.tokens) > _MAX_TOKENS:
            raise Unsupported

    def peek(self):
        if self.index == len(self.tokens):
            return ""
        token = self.tokens[self.index]
        return _COMMANDS.get(token, token)

    def take(self):
        value = self.peek()
        if not value:
            raise Invalid
        self.index += 1
        return value

    def expect(self, token):
        if self.take() != token:
            raise Invalid

    def expression(self, depth=0):
        value = self.product(depth)
        while self.peek() in ("+", "-"):
            op = self.take()
            rhs = self.product(depth)
            value = _bounded(value + rhs if op == "+" else value - rhs)
        return value

    def product(self, depth):
        value = self.unary(depth)
        while True:
            token = self.peek()
            if token in ("*", "/"):
                self.take()
                rhs = self.unary(depth)
                value = _multiply(value, rhs) if token == "*" else _divide(value, rhs)
            elif token in ("(", "{", "pi", "sqrt", "frac", *_TRIG_NAMES) or (len(token) == 1 and token.isalpha()):
                value = _multiply(value, self.unary(depth))
            else:
                return value

    def unary(self, depth):
        if depth >= _MAX_DEPTH:
            raise Unsupported
        if self.peek() in ("+", "-"):
            sign = self.take()
            value = self.unary(depth + 1)
            return -value if sign == "-" else value
        value = self.atom(depth)
        if self.peek() == "^":
            self.take()
            value = _power(value, self.unary(depth + 1))
        return value

    def tex_argument(self, depth):
        # Unbraced TeX arguments consume a single digit, so \frac43 is 4/3.
        token = self.peek()
        if len(token) > 1 and token.isdigit():
            self.tokens[self.index] = token[1:]
            return sp.Integer(token[0])
        return self.atom(depth)

    def atom(self, depth):
        if depth >= _MAX_DEPTH:
            raise Unsupported
        token = self.take()
        if token in ("(", "{"):
            value = self.expression(depth + 1)
            self.expect(")" if token == "(" else "}")
            return value
        if token == "frac":
            lhs = self.tex_argument(depth + 1)
            rhs = self.tex_argument(depth + 1)
            return _divide(lhs, rhs)
        if token == "sqrt":
            value = self.tex_argument(depth + 1)
            if not value.is_Rational or value < 0 or max(value.p, value.q) > _MAX_ROOT_PART:
                raise Unsupported
            return sp.sqrt(value)
        if token in _TRIG_NAMES:
            if self.peek() in ("(", "{"):
                return _trig(token, self.atom(depth + 1))
            if not self.peek():
                raise Invalid
            if len(self.peek()) != 1 or not self.peek().isalpha():
                raise Unsupported
            return _trig(token, self.unary(depth + 1))
        if token == "pi":
            return sp.pi
        if token == "i":
            return sp.I
        if re.fullmatch(r"(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)", token):
            if len(token.replace(".", "")) > _MAX_DIGITS:
                raise Unsupported
            return sp.Rational(token)
        if token.isascii() and len(token) == 1 and token.isalpha():
            return sp.Symbol(token)
        if token in ("+", "-", "=", ")", "}", ",", "/", "*", "^"):
            raise Invalid
        raise Unsupported


def _unwrap(text):
    text = text.strip()
    for left, right in ((r"\[", r"\]"), (r"\(", r"\)"), ("$$", "$$"), ("$", "$")):
        if text.startswith(left):
            if not text.endswith(right) or len(text) <= len(left) + len(right):
                raise Invalid
            text = text[len(left):-len(right)].strip()
            break
    for box in (r"\boxed", r"\fbox"):
        if box not in text:
            continue
        if not text.startswith(box) or text.count(box) != 1:
            raise Invalid
        text = text[len(box):].strip()
        if not text.startswith("{"):
            raise Invalid
        depth = 0
        for match in re.finditer(r"\\[{}]|[{}]", text):
            if len(match[0]) != 1:
                continue
            depth += 1 if match[0] == "{" else -1
            if depth == 0:
                if match.end() != len(text):
                    raise Invalid
                return text[1:-1].strip()
        raise Invalid
    return text


def _split(text, separator):
    depth = 0
    start = 0
    parts = []
    for token in re.finditer(r"\\[A-Za-z]+|\\[{}]|[\[\](){}=,±]", text):
        symbol = token[0]
        if symbol in ("(", "[", "{", r"\{"):
            depth += 1
            if depth > _MAX_DEPTH:
                raise Unsupported
        elif symbol in (")", "]", "}", r"\}"):
            depth -= 1
            if depth < 0:
                raise Invalid
        elif symbol == separator and depth == 0:
            parts.append(text[start:token.start()].strip())
            start = token.end()
    if depth:
        raise Invalid
    parts.append(text[start:].strip())
    return parts


def _has_outer_pair(text):
    depth = 0
    for match in re.finditer(r"\\[{}]|[\[\](){}]", text):
        depth += 1 if match[0] in ("[", "(", "{", r"\{") else -1
        if depth == 0:
            return match.end() == len(text)
    return False


def _scalar(text):
    parser = _Parser(text)
    value = parser.expression()
    if parser.peek():
        raise Invalid
    return value


def _collection(kind, items, *, unordered=False):
    if unordered:
        items = sorted(set(items))
    return kind + "(" + ",".join(items) + ")"


def _members(text, depth):
    members = []
    for part in _split(text, ","):
        alternatives = _split(part, "±")
        if len(alternatives) > 2:
            raise Unsupported
        if len(alternatives) == 1:
            members.append(_canonical(part, depth + 1))
        else:
            left, right = alternatives
            members.extend(_canonical(left + sign + right, depth + 1) for sign in ("+", "-"))
    return members


def _canonical(text, depth=0):
    if not text:
        raise Invalid
    if depth > _MAX_DEPTH:
        raise Unsupported
    # Preserve structural commas in tuples and sets, even before three digits.
    group = r"-?\d{1,3}(?:,(?:\\!\s*)?\d{3})+(?:\.\d+)?"
    currency = text.startswith(r"\$")
    amount = text[2:] if currency else text
    if re.fullmatch(group, amount):
        text = (r"\$" if currency else "") + re.sub(r",|\\!|\s", "", amount)
    text = re.sub(r"\\(?:left|right)\b|\\[,!;:]", "", text).strip()
    text = re.sub(r"\\pm\b", "±", text).replace("−", "-").replace("π", r"\pi")
    text = re.sub(r"\\operatorname\{(sin|cos|tan|cot)\}", r"\\\1", text)
    label = re.fullmatch(r"\\(?:text|mbox)\{\s*(.*?)\s*\}", text)
    if label and _LABEL.fullmatch(label[1]):
        text = label[1]
    if _LABEL.fullmatch(text) and len(text) > 1:
        if text.startswith("("):
            return _canonical(text[1:-1], depth + 1)
        if re.fullmatch(r"[A-Za-z]+", text) and len(text) >= 3 and text not in ("infinity", "sqrt", "frac", *_TRIG_NAMES):
            return "label:" + text.casefold()
    if re.fullmatch(r"[+-]?(?:\\infty|inf(?:inity)?|∞)", text):
        return "-infinity" if text.startswith("-") else "infinity"

    if text.startswith(r"\$"):
        return "dollars:" + _canonical(text[2:], depth + 1)
    unit = _UNIT.search(text)
    if unit:
        marker = unit[1] or "degree"
        return f"{marker.rstrip('s')}{unit[2] or ''}:" + _canonical(text[:unit.start()], depth + 1)

    radix = re.fullmatch(r"([0-9]+)_([0-9]|\{[0-9]+\})", text)
    if radix:
        digits, base = radix.groups()
        if len(digits) > _MAX_DIGITS or len(base) > 4:
            raise Unsupported
        base = int(base.strip("{}"))
        if not 2 <= base <= 10 or any(int(digit) >= base for digit in digits):
            raise Invalid
        return f"radix{base}:{digits.lstrip('0') or '0'}"

    matrix = re.fullmatch(r"\\begin\{([bp]?matrix)\}(.*?)\\end\{\1\}", text, re.DOTALL)
    if matrix:
        rows = [row.split("&") for row in matrix[2].split(r"\\")]
        if len({len(row) for row in rows}) != 1:
            raise Invalid
        if len(rows) * len(rows[0]) > _MAX_TERMS:
            raise Unsupported
        return _collection("matrix", [
            _collection("row", [_canonical(field.strip(), depth + 1) for field in row])
            for row in rows
        ])

    variants = _split(text, r"\cup")
    if len(variants) > 1:
        intervals = [_canonical(part, depth + 1) for part in variants]
        if any(not part.startswith(("pair[", "pair(")) for part in intervals):
            raise Invalid
        return _collection("union", intervals, unordered=True)
    membership = _split(text, r"\in")
    if len(membership) > 1:
        if len(membership) != 2 or not re.fullmatch("[A-Za-z]", membership[0]):
            raise Unsupported
        interval = _canonical(membership[1], depth + 1)
        if not interval.startswith(("pair[", "pair(")):
            raise Unsupported
        return interval
    if text.startswith(r"\{") and text.endswith(r"\}"):
        body = text[2:-2].strip()
        return _collection("set", _members(body, depth) if body else [], unordered=True)

    parts = _split(text, ",")
    if len(parts) > 1 or len(_split(text, "±")) > 1:
        return _collection("set", _members(text, depth), unordered=True)
    if text[0] in "([" and text[-1] in ")]":
        # Adjacent parenthesized factors also start and end with parentheses.
        if not _has_outer_pair(text):
            return str(_scalar(text))
        parts = _split(text[1:-1], ",")
        if len(parts) > 1:
            if not (text[0] == "(" and text[-1] == ")") and len(parts) != 2:
                raise Invalid
            values = [_canonical(part, depth + 1) for part in parts]
            if len(values) == 2:
                if (values[0] == "-infinity" and text[0] != "(") or (
                    values[1] == "infinity" and text[-1] != ")"
                ):
                    raise Invalid
                return _collection("pair" + text[0] + text[-1], values)
            return _collection("tuple", values)

    equations = _split(text, "=")
    if len(equations) > 1:
        if len(equations) != 2:
            raise Invalid
        difference = _bounded(_scalar(equations[0]) - _scalar(equations[1]))
        if difference.is_number:
            raise Invalid
        nonconstant = [term.as_coeff_Mul() for term in sp.Add.make_args(difference) if term.free_symbols]
        lead, _ = max(nonconstant, key=lambda item: sp.default_sort_key(item[1]))
        return "eq:" + str(_divide(difference, lead))

    mixed = re.fullmatch(r"(-?)(\d+)\s*\\(?:d|t)?frac\{(\d+)\}\{(\d+)\}", text)
    if mixed and all(len(group) <= _MAX_DIGITS for group in mixed.groups()[1:]):
        sign, whole, top, bottom = mixed.groups()
        if 0 < int(top) < int(bottom):
            return str(sp.Rational(sign + whole) + sp.Rational(sign + top, bottom))
    return str(_scalar(text))


def _parse(answer):
    if len(answer) > _MAX_CHARS:
        raise Unsupported
    return _canonical(_unwrap(answer))


def normalize(answer: str) -> str | None:
    """Return one deterministic voting key, or None for an unsuitable answer."""
    try:
        return _parse(answer)
    except (Invalid, Unsupported):
        return None


@lru_cache(maxsize=500)
def _reference(answer):
    return normalize(answer)


def grade(case: QualityCase, answer: str) -> dict:
    """Compare a final answer to its pinned reference and expose parser failures."""
    try:
        prediction = _parse(answer)
    except Invalid:
        return dict(correct=False, status="invalid", prediction=None)
    except Unsupported:
        return dict(correct=False, status="unsupported", prediction=None)
    expected = _reference(case.data["answer"])
    if expected is None:
        return dict(correct=False, status="unsupported", prediction=prediction)
    correct = prediction == expected
    return dict(correct=correct, status="correct" if correct else "wrong", prediction=prediction)
