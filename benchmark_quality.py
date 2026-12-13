"""Final-answer scoring for the Basil numeric benchmarks."""

import re
from dataclasses import dataclass

from reasoning_text import extract_answer

MAX_NEW_TOKENS = 128
FINAL_NUMBER_SUFFIX = " Give only the final number."
NUMBER = r"[+-]?[0-9]+(?:\.[0-9]+)?"


def extract_final_number(answer, *, think=False):
    """Read a complete final answer without searching prose for stray numbers."""
    answer = extract_answer(answer, think=think).strip()
    fences = re.findall(r"(?m)^[ \t]*```", answer)
    if fences:
        # Ignore earlier complete fenced examples and only read a final numeric fence.
        if len(fences) % 2:
            return None
        fence = re.search(r"(?m)^[ \t]*```[\w+-]*[ \t]*\n\s*(" + NUMBER + r")\s*\n[ \t]*```\Z", answer)
        if fence:
            return fence[1]

    boxed = r"\\boxed\{\s*(" + NUMBER + r")\s*\}"
    wrappers = ((r"\[", r"\]"), (r"\(", r"\)"), ("$$", "$$"), ("$", "$"))
    for left, right in wrappers:
        pattern = re.escape(left) + r"\s*" + boxed + r"\s*" + re.escape(right) + r"\.?$"
        match = re.search(pattern, answer)
        if match:
            return match[1]

    if any(answer.count(left) != answer.count(right) for left, right in wrappers[:2]):
        return None

    match = re.search(r"(?:^|\n)[ \t]*" + boxed + r"\.?$", answer)
    if match:
        return match[1]

    if r"\boxed" in answer or answer.endswith("```"):
        return None
    final_line = answer.split("\n")[-1].strip()
    for left, right in wrappers:
        if final_line.startswith(left) and final_line.endswith(right):
            final_line = final_line[len(left):-len(right)].strip()
            break
    plain = re.fullmatch(r"(?:[Ff]inal answer:\s*)?(" + NUMBER + r")\.?", final_line)
    return plain[1] if plain else None


def score_answer(answer, expected, finish_reason, *, think=False):
    """Score only outputs that terminated with EOS."""
    if finish_reason in {"length", "context_length"}:
        return {"final_answer": None, "correct": None}
    if finish_reason != "stop":
        raise ValueError(f"Unknown finish reason {finish_reason!r}")
    final_answer = extract_final_number(answer, think=think)
    return {"final_answer": final_answer, "correct": final_answer == expected}


def replay_legacy(row):
    """Rescore rows recorded before finish reasons and exact input were stored."""
    reason = "length" if row["tokens"] >= MAX_NEW_TOKENS else "stop"
    return {
        **row,
        "input": row["prompt"] + FINAL_NUMBER_SUFFIX,
        "finish_reason": reason,
        **score_answer(row["answer"], row["expected"], reason),
    }


@dataclass(frozen=True)
class Case:
    task: str
    prompt: str
    expected: str

    @property
    def input(self):
        return self.prompt + FINAL_NUMBER_SUFFIX


BASE_CASES = (
    Case("arithmetic", "What is 2 + 2?", "4"),
    Case("arithmetic", "What is 17 times 23?", "391"),
    Case("reasoning", "Solve 3x + 7 = 28. What is x?", "7"),
    Case("reasoning", "A train travels 90 km in 75 minutes. What is its average speed in km/h?", "72"),
    Case("code", "What does Python print here? print(sum(range(2, 9, 2)))", "20"),
    Case("reasoning", "What is the binary representation of decimal 13?", "1101"),
)

EXPANDED_CASES = BASE_CASES + (
    Case("arithmetic", "What is 125 - 8 * 9?", "53"),
    Case("arithmetic", "What is 15 percent of 240?", "36"),
    Case("arithmetic", "What is -18 divided by 3, plus 2?", "-4"),
    Case("reasoning",
         "A theater has 12 rows with 18 seats each. The first two rows are reserved and cannot be sold. "
         "The theater sold 145 tickets for the remaining rows. How many seats can still be sold?",
         "35"),
    Case("reasoning",
         "A delivery van starts with 48 boxes. At its first stop it delivers one quarter of the boxes. "
         "At its second stop it picks up 8 boxes. At its third stop it delivers half of the boxes "
         "currently on board. How many boxes are left in the van?",
         "22"),
    Case("reasoning",
         "A club buys 5 identical balls and 3 identical nets for 85 dollars in total. Each ball costs "
         "8 dollars. The shop refunds the price of one net and adds a 4 dollar handling fee. "
         "How many dollars did the club pay after the refund and fee?",
         "74"),
    Case("code", "What integer does Python print? print(len({n % 4 for n in range(3, 11)}))", "4"),
    Case("code", "What integer does Python print? print(sum([3, 7, 11, 15, 19][1::2]))", "22"),
    Case("code", "What integer does this Python code print?\n"
         "x = 1\nfor n in range(1, 4):\n    x = 2 * x + n\nprint(x)", "19"),
)
