"""Format and grade GSM8K questions with exact rational arithmetic."""

from __future__ import annotations

import re
from fractions import Fraction
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from quality_data import QualityCase


_INTEGER = r"(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)"
_NUMBER = rf"[+-]?(?:{_INTEGER}(?:\.[0-9]+)?|\.[0-9]+)"
_RATIONAL = re.compile(rf"({_NUMBER})(?:\s*/\s*({_NUMBER}))?")
_LATEX_FRAC = re.compile(rf"([+-]?)\\[dt]?frac\{{\s*({_NUMBER})\s*\}}\{{\s*({_NUMBER})\s*\}}")
_FINAL_LABEL = re.compile(r"(?im)^\s*(?:####|final answer\s*:|(?:the )?answer is\b)[ \t]*")
_TERMINAL_BOX = re.compile(r"(?:\\\[\s*|\\\(\s*|\$\$?\s*)?\\boxed\{[^\n]+\}(?:\s*(?:\\\]|\\\)|\$\$?))?\.?$")
_UNITS = (
    r"%|\\%|percent|cents?|dollars?|usd|euros?|pounds?|"
    r"seconds?|minutes?|hours?|days?|weeks?|months?|years?|"
    r"mm|cm|m|km|kg|g|lbs?|oz|meters?|kilometers?|miles?|feet|foot|inches?|"
    r"liters?|gallons?|units?|people|students?|items?|eggs?|bolts?(?: of fabric)?"
)
_UNIT_SUFFIX = re.compile(rf"\s*(?:\\text\{{\s*(?:{_UNITS})\s*\}}|(?:{_UNITS}))$", re.IGNORECASE)
_WRAPPERS = (
    ("**", "**"), ("`", "`"), ("\\[", "\\]"), ("\\(", "\\)"),
    ("$$", "$$"), ("$", "$"), ("\\boxed{", "}"),
)


def prompt(case: QualityCase) -> str:
    return f"{case.data['question'].strip()}\n\nGive the final number on a line starting with 'Final answer:'."


def _candidate(answer: str) -> str:
    answer = answer.strip()
    labels = list(_FINAL_LABEL.finditer(answer))
    if len(labels) > 1:
        return ""
    if labels:
        return answer[labels[0].end():].strip()
    if match := _TERMINAL_BOX.search(answer):
        return match[0]
    return answer


def normalize(answer: str) -> str | None:
    """Return a reduced rational string for one complete final numeric answer.

    Percentages and recognized measurement or currency units retain the stated
    magnitude. Arithmetic prose, expressions, and mixed-unit values are invalid.
    """
    value = _candidate(answer).removesuffix(".").strip().replace("−", "-")
    if not value or len(value) > 256:
        return None
    for left, right in _WRAPPERS:
        if value.startswith(left) and value.endswith(right) and len(value) > len(left) + len(right):
            value = value[len(left):-len(right)].strip()

    value = _UNIT_SUFFIX.sub("", value).strip()
    currency = re.fullmatch(r"([+-]?)\s*[$€£]\s*(.+)", value)
    if currency:
        value = currency[1] + currency[2]

    if latex := _LATEX_FRAC.fullmatch(value):
        sign, numerator, denominator = latex.groups()
    elif rational := _RATIONAL.fullmatch(value):
        sign = ""
        numerator, denominator = rational.groups()
    else:
        return None

    try:
        result = Fraction(numerator.replace(",", ""))
        if denominator is not None:
            result /= Fraction(denominator.replace(",", ""))
    except ZeroDivisionError:
        return None
    return str(-result if sign == "-" else result)


def grade(case: QualityCase, answer: str) -> dict:
    canonical = case.data["answer"].rpartition("####")
    expected = normalize(canonical[2]) if canonical[1] else None
    prediction = normalize(answer)
    if expected is None:
        status = "unsupported"
    elif prediction is None:
        status = "invalid"
    else:
        status = "correct" if prediction == expected else "wrong"
    return {"correct": status == "correct", "status": status, "prediction": prediction}
