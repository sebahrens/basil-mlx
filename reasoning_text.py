"""Extract answer text from native Basil reasoning completions."""

import re


_THINK_MARKER = re.compile(r"<\s*/?\s*think\b|</?(?:t|th|thi|thin)(?=>|\Z)", re.IGNORECASE)


def extract_answer(text: str, *, think: bool = False) -> str:
    """Return the answer after a single closed leading think block.

    Native thinking requires both delimiters. Plain completions may omit both.
    An incomplete or malformed boundary yields an empty answer. Preserve code
    indentation in the payload and leave interpretation to the task scorer.
    """
    text = text.rstrip()
    if not _THINK_MARKER.search(text):
        return "" if think else text.lstrip("\r\n")

    text = text.lstrip()
    if not text.startswith("<think>"):
        return ""
    thought, close, answer = text[len("<think>"):].partition("</think>")
    if not close or _THINK_MARKER.search(thought) or _THINK_MARKER.search(answer):
        return ""
    return answer.lstrip("\r\n")
