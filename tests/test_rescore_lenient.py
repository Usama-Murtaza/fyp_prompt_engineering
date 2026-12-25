"""Tests for the lenient re-reading rules used only in the sensitivity analysis."""
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("rescore_lenient", Path(__file__).resolve().parents[1] / "scripts" / "rescore_lenient.py")
rl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rl)


def test_lenient_multiple_choice():
    assert rl.lenient_mc("Working it out...\n\nThe correct answer is C.", 4) == "C"
    assert rl.lenient_mc("so option (B) fits", 4) == "B"
    assert rl.lenient_mc("Reasoning here.\n**D**", 4) == "D"
    assert rl.lenient_mc("The answer is E", 4) is None                  # not a valid option for MMLU
    assert rl.lenient_mc("I'm ready to answer. What is the next question?", 4) is None
    assert rl.lenient_mc("A bank is a place", 5) is None                 # a word starting with A is not an answer


def test_lenient_number():
    assert rl.lenient_number("so 160 - 13 = 147.") == 147
    assert rl.lenient_number("She earns $1,200 per month") == 1200
    assert rl.lenient_number("no digits here") is None
