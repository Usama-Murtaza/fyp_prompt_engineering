"""Tests for src/preprocessing.py. Run with:  python -m pytest"""
from src.preprocessing import (canonical_number, gsm8k_gold, normalise_text,
                               prepare_commonsenseqa, prepare_gsm8k, prepare_mmlu)


def test_normalise_replaces_curly_quotes_and_dashes():
    assert normalise_text("Janet\u2019s ducks \u2014 \u201cfresh\u201d") == "Janet's ducks - \"fresh\""


def test_normalise_collapses_spaces_but_keeps_line_breaks():
    assert normalise_text("  a   b\t c \r\n\r\n\r\n d  ") == "a b c\n\nd"


def test_normalise_keeps_superscripts():
    assert normalise_text("x\u00b2 + 1") == "x\u00b2 + 1"


def test_canonical_number_formats():
    assert canonical_number("1,000") == "1000"
    assert canonical_number("$18") == "18"
    assert canonical_number("18.50") == "18.5"
    assert canonical_number("7.0") == "7"
    assert canonical_number("-3") == "-3"
    assert canonical_number("25%") == "25"
    assert canonical_number("100") == "100"
    assert canonical_number("0.0") == "0"


def test_canonical_number_rejects_non_numbers():
    assert canonical_number("eighteen") is None
    assert canonical_number("") is None
    assert canonical_number(None) is None
    assert canonical_number("nan") is None


def test_gsm8k_gold_uses_text_after_hashes():
    sol = "Janet sells 16 - 3 - 4 = <<16-3-4=9>>9 duck eggs.\n#### 18"
    assert gsm8k_gold(sol) == "18"
    assert gsm8k_gold("no final answer here") is None


def test_prepare_mmlu_valid_and_invalid():
    row = {"question": "Q?", "subject": "anatomy", "choices": ["a", "b", "c", "d"], "answer": 2}
    item, reason = prepare_mmlu(row, 7, "test")
    assert reason is None and item["gold_text"] == "c" and item["item_id"] == "mmlu-test-00007"
    assert prepare_mmlu({**row, "choices": ["a", "b", "c"]}, 0, "test") == (None, "wrong_option_count")
    assert prepare_mmlu({**row, "choices": ["a", "a", "c", "d"]}, 0, "test") == (None, "duplicate_options")
    # Options that differ only in letter case are different answers (MMLU formal logic)
    assert prepare_mmlu({**row, "choices": ["Sc", "sC", "c", "d"]}, 0, "test")[1] is None
    assert prepare_mmlu({**row, "answer": 4}, 0, "test") == (None, "invalid_gold")


def test_prepare_gsm8k():
    item, reason = prepare_gsm8k({"question": "How many?", "answer": "work\n#### 1,200"}, 3, "test")
    assert reason is None and item["gold_number"] == "1200"
    assert prepare_gsm8k({"question": "How many?", "answer": "#### lots"}, 3, "test") == (None, "unparseable_gold")


def test_prepare_commonsenseqa():
    row = {"id": "abc", "question": "Where?", "question_concept": "door",
           "choices": {"label": ["A", "B", "C", "D", "E"], "text": ["bank", "mall", "park", "shop", "home"]},
           "answerKey": "B"}
    item, reason = prepare_commonsenseqa(row, 0, "validation")
    assert reason is None and item["gold_text"] == "mall" and item["item_id"] == "csqa-abc"
    assert prepare_commonsenseqa({**row, "answerKey": ""}, 0, "test") == (None, "invalid_gold")
