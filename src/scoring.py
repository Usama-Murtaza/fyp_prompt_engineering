"""Deterministic, rule-based answer extraction and scoring (proposal 2.5.1; decision 14 = strict).

Rules:
  1. The answer must follow an "Answer:" marker. The LAST marker counts, because a
     chain-of-thought explanation may mention "answer" earlier.
  2. Harmless decoration is tolerated: letter case of the word "Answer", markdown bold (**),
     brackets, quotes, a trailing full stop, option text after the letter, and the answer
     being on the line directly after an empty "Answer:".
  3. No guessing from free text. No marker -> parse_status "no_marker" (scored incorrect).
     A marker without a usable letter/number -> "invalid_value" (scored incorrect).
  4. GSM8K numbers go through the same canonical_number() as the gold answers, so
     "$1,200.00" and "1200" compare equal.
  5. If the model starts inventing a NEW question (a line beginning "Question:" after its own
     text, imitating the few-shot pattern), everything from that line on is ignored.
  6. No language model is ever used for grading.
"""
import re

from src.preprocessing import canonical_number

MARKER = re.compile(r"answer\s*\**\s*:", re.IGNORECASE)
LEADING_JUNK = " \t*_`\"'([{"
UPPER_LETTER = re.compile(r"^([A-E])(?![A-Za-z0-9])")          # "B", "B.", "B)", "B. hippocampus"
LONE_LOWER = re.compile(r"^([a-e])[\s.)\]*_`'\"]*$")            # "b" or "b." alone, never "a bank"
NEW_QUESTION = re.compile(r"\n\s*Question\s*:", re.IGNORECASE)
NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")

PARSE_OK, NO_MARKER, INVALID_VALUE, EMPTY = "ok", "no_marker", "invalid_value", "empty_response"


def answer_text_after_last_marker(response: str):
    """Return the text after the last 'Answer:' marker, or None if there is no marker."""
    response = NEW_QUESTION.split(response, maxsplit=1)[0]     # rule 5
    matches = list(MARKER.finditer(response))
    if not matches:
        return None
    rest = response[matches[-1].end():]
    lines = rest.split("\n")
    first = lines[0].strip(" \t*_`")
    if first:
        return first
    for line in lines[1:]:                       # "Answer:" then the value on the next line
        if line.strip(" \t*_`"):
            return line.strip(" \t*_`")
    return ""


def parse_multiple_choice(response: str, n_options: int):
    """Return (letter or None, parse_status)."""
    if not response or not response.strip():
        return None, EMPTY
    text = answer_text_after_last_marker(response)
    if text is None:
        return None, NO_MARKER
    text = text.lstrip(LEADING_JUNK)
    m = UPPER_LETTER.match(text) or LONE_LOWER.match(text)
    if not m:
        return None, INVALID_VALUE
    letter = m.group(1).upper()
    if letter not in "ABCDE"[:n_options]:
        return None, INVALID_VALUE
    return letter, PARSE_OK


def parse_numeric(response: str):
    """Return (canonical number string or None, parse_status). Uses the first number after the marker."""
    if not response or not response.strip():
        return None, EMPTY
    text = answer_text_after_last_marker(response)
    if text is None:
        return None, NO_MARKER
    m = NUMBER.search(text.replace("$", ""))
    value = canonical_number(m.group(0)) if m else None
    return (value, PARSE_OK) if value is not None else (None, INVALID_VALUE)


def parse_and_score(response: str, prompt: dict):
    """Parse a model response for the item described by a build_prompt() dict.

    Returns (predicted, parse_status, correct) where correct is 1 or 0.
    """
    if prompt["answer_type"] == "multiple_choice":
        predicted, status = parse_multiple_choice(response, len(prompt["options_shown"]))
    else:
        predicted, status = parse_numeric(response)
    correct = int(status == PARSE_OK and predicted == prompt["gold"])
    return predicted, status, correct
