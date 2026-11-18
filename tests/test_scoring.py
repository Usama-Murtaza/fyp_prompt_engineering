"""Tests for src/scoring.py, using realistic model outputs. Run with:  python -m pytest"""
import pytest

from src.scoring import (EMPTY, INVALID_VALUE, NO_MARKER, PARSE_OK, parse_and_score,
                         parse_multiple_choice, parse_numeric)


@pytest.mark.parametrize("response, expected", [
    ("Answer: B", "B"),
    ("answer: b", "B"),                                            # lone lower-case letter
    ("**Answer: C**", "C"),
    ("**Answer:** D", "D"),
    ("Answer: (A)", "A"),
    ("Answer: B. hippocampus", "B"),
    ("Answer: B) hippocampus", "B"),
    ("Answer:\nE", "E"),                                           # value on the next line
    ("Step 1: the answer depends on X.\nStep 2: ...\nAnswer: D", "D"),   # last marker wins
    ("I think the answer is A.\nAnswer: C", "C"),
    ("Answer: B\n\nQuestion: Which organ filters blood?\nA. heart\nAnswer: A", "B"),   # invented follow-up ignored
])
def test_multiple_choice_accepted_formats(response, expected):
    assert parse_multiple_choice(response, 5) == (expected, PARSE_OK)


@pytest.mark.parametrize("response, status", [
    ("The answer is B.", NO_MARKER),              # strict: no guessing from free text
    ("B", NO_MARKER),
    ("Answer: a bank", INVALID_VALUE),            # lower-case "a" used as an English word
    ("Answer: none of the above", INVALID_VALUE),
    ("Answer: E", INVALID_VALUE),                 # E does not exist for a 4-option question
    ("", EMPTY),
    ("Let me think step by step. First,", NO_MARKER),   # cut off before answering
])
def test_multiple_choice_rejected(response, status):
    n = 4 if response == "Answer: E" else 5
    assert parse_multiple_choice(response, n) == (None, status)


@pytest.mark.parametrize("response, expected", [
    ("Answer: 18", "18"),
    ("Answer: $1,200.00", "1200"),
    ("Answer: 18 dollars", "18"),
    ("**Answer: 7.50**", "7.5"),
    ("Answer: -3", "-3"),
    ("16 - 3 - 4 = 9 eggs. 9 * 2 = 18.\nAnswer: 18", "18"),
    ("Answer: 5\nWait, let me recheck.\nAnswer: 6", "6"),       # last marker wins
])
def test_numeric_accepted(response, expected):
    assert parse_numeric(response) == (expected, PARSE_OK)


@pytest.mark.parametrize("response, status", [
    ("The total is 18.", NO_MARKER),
    ("Answer: eighteen", INVALID_VALUE),
    ("   ", EMPTY),
])
def test_numeric_rejected(response, status):
    assert parse_numeric(response) == (None, status)


def test_parse_and_score_uses_gold_from_prompt():
    mc = {"answer_type": "multiple_choice", "options_shown": ["a", "b", "c", "d"], "gold": "C"}
    assert parse_and_score("Answer: C", mc) == ("C", PARSE_OK, 1)
    assert parse_and_score("Answer: A", mc) == ("A", PARSE_OK, 0)
    assert parse_and_score("no idea", mc) == (None, NO_MARKER, 0)
    num = {"answer_type": "numeric", "options_shown": None, "gold": "1200"}
    assert parse_and_score("Answer: 1,200", num) == ("1200", PARSE_OK, 1)
