"""Text normalisation, gold-answer canonicalisation and item validity checks.

Implements proposal Section 2.6.4 (normalisation, gold canonicalisation) and the
exclusion rule in Section 2.6.3 (malformed or ambiguous gold answers are removed
and counted).
"""
import re
import unicodedata
from decimal import Decimal, InvalidOperation

# Typographic characters replaced by plain ASCII so formatting is identical everywhere.
_CHAR_MAP = {
    "\u2018": "'", "\u2019": "'", "\u201a": "'", "\u201b": "'",   # curly single quotes
    "\u201c": '"', "\u201d": '"', "\u201e": '"',                   # curly double quotes
    "\u2013": "-", "\u2014": "-", "\u2212": "-",                   # en dash, em dash, minus sign
    "\u00a0": " ", "\u2009": " ", "\u202f": " ",                   # non-breaking / thin spaces
    "\u2026": "...",                                               # ellipsis
}


def normalise_text(text) -> str:
    """Return text with consistent encoding, quotes, dashes, spaces and line endings.

    NFC (not NFKC) is used on purpose: NFKC would turn "x\u00b2" into "x2" and change
    the meaning of maths questions.
    """
    if text is None:
        return ""
    text = unicodedata.normalize("NFC", str(text))
    for old, new in _CHAR_MAP.items():
        text = text.replace(old, new)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)          # runs of spaces/tabs -> one space
    text = re.sub(r" *\n *", "\n", text)         # no spaces around line breaks
    text = re.sub(r"\n{3,}", "\n\n", text)       # at most one blank line
    return text.strip()


def canonical_number(text):
    """Turn a number written in any common style into one canonical string.

    Examples: "1,000" -> "1000", "$18" -> "18", "18.50" -> "18.5", "7.0" -> "7",
    "-3" -> "-3", "25%" -> "25". Returns None if the text is not a number.
    """
    if text is None:
        return None
    s = str(text).strip()
    for symbol in (",", "$", "\u20ac", "\u00a3", " "):   # thousands separators and currency
        s = s.replace(symbol, "")
    s = s.rstrip(".")
    if s.endswith("%"):
        s = s[:-1]
    if not s:
        return None
    try:
        value = Decimal(s)
    except InvalidOperation:
        return None
    if not value.is_finite():
        return None
    out = format(value.normalize(), "f")
    if "." in out:
        out = out.rstrip("0").rstrip(".")
    return "0" if out in ("-0", "") else out


def gsm8k_gold(answer_field):
    """Extract the canonical final answer from a GSM8K solution ending in '#### N'."""
    if not answer_field or "####" not in answer_field:
        return None
    return canonical_number(answer_field.split("####")[-1])


def _check_options(options):
    """Return a reason string if the option list is unusable, else None."""
    if any(not o for o in options):
        return "empty_option"
    # Exact match only: in MMLU formal logic, "Sc" and "sC" are different answers.
    if len(set(options)) != len(options):
        return "duplicate_options"
    return None


def prepare_mmlu(row: dict, index: int, split: str):
    """Validate and canonicalise one MMLU row. Returns (item, None) or (None, reason)."""
    question = normalise_text(row.get("question"))
    options = [normalise_text(c) for c in (row.get("choices") or [])]
    gold = row.get("answer")
    if not question:
        return None, "empty_question"
    if len(options) != 4:
        return None, "wrong_option_count"
    reason = _check_options(options)
    if reason:
        return None, reason
    if not isinstance(gold, int) or not 0 <= gold < 4:
        return None, "invalid_gold"
    return {
        "benchmark": "mmlu", "item_id": f"mmlu-{split}-{index:05d}",
        "source_split": split, "source_index": index,
        "subject": row.get("subject"), "question": question,
        "options": options, "gold_text": options[gold], "gold_number": None,
    }, None


def prepare_gsm8k(row: dict, index: int, split: str):
    """Validate and canonicalise one GSM8K row. Returns (item, None) or (None, reason)."""
    question = normalise_text(row.get("question"))
    gold = gsm8k_gold(row.get("answer"))
    if not question:
        return None, "empty_question"
    if gold is None:
        return None, "unparseable_gold"
    return {
        "benchmark": "gsm8k", "item_id": f"gsm8k-{split}-{index:04d}",
        "source_split": split, "source_index": index,
        "subject": None, "question": question,
        "options": None, "gold_text": None, "gold_number": gold,
    }, None


def prepare_commonsenseqa(row: dict, index: int, split: str):
    """Validate and canonicalise one CommonsenseQA row. Returns (item, None) or (None, reason)."""
    question = normalise_text(row.get("question"))
    choices = row.get("choices") or {}
    labels = list(choices.get("label") or [])
    options = [normalise_text(t) for t in (choices.get("text") or [])]
    key = (row.get("answerKey") or "").strip()
    if not question:
        return None, "empty_question"
    if len(options) != 5 or labels != ["A", "B", "C", "D", "E"]:
        return None, "wrong_option_count"
    reason = _check_options(options)
    if reason:
        return None, reason
    if key not in labels:
        return None, "invalid_gold"
    return {
        "benchmark": "commonsenseqa", "item_id": f"csqa-{row.get('id')}",
        "source_split": split, "source_index": index,
        "subject": row.get("question_concept"), "question": question,
        "options": options, "gold_text": options[labels.index(key)], "gold_number": None,
    }, None


PREPARERS = {"mmlu": prepare_mmlu, "gsm8k": prepare_gsm8k, "commonsenseqa": prepare_commonsenseqa}
