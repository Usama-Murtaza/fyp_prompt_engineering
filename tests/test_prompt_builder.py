"""Tests for src/prompt_builder.py. Run with:  python -m pytest"""
import pytest

from src.prompt_builder import build_prompt, load_templates, read_template, shuffled_options, wrap_llama3

MC = {"benchmark": "mmlu", "item_id": "mmlu-test-00001", "subject": "anatomy", "question": "Which bone?",
      "options": ["femur", "tibia", "ulna", "radius"], "gold_text": "ulna", "gold_number": None}
NUM = {"benchmark": "gsm8k", "item_id": "gsm8k-test-0001", "subject": None, "question": "2 + 2?",
       "options": None, "gold_text": None, "gold_number": "4"}
EX_MC = {"anatomy": [dict(MC, item_id=f"mmlu-dev-0000{i}", question=f"Example {i}?") for i in range(3)]}
EX_NUM = [dict(NUM, item_id=f"gsm8k-train-000{i}", question=f"{i} + 1?", gold_number=str(i + 1)) for i in range(3)]


@pytest.fixture(scope="module")
def templates():
    return load_templates()


def test_gold_letter_points_to_gold_text():
    for seed in (101, 202, 303):
        order, letter = shuffled_options(MC, seed)
        assert order["ABCD".index(letter)] == "ulna" and sorted(order) == sorted(MC["options"])


def test_shuffle_is_reproducible_and_seed_dependent():
    assert shuffled_options(MC, 101) == shuffled_options(MC, 101)
    orders = {tuple(shuffled_options(MC, s)[0]) for s in range(100, 130)}
    assert len(orders) > 1


def test_option_order_identical_across_strategies(templates):
    shown = {s: build_prompt(MC, s, 202, templates, EX_MC)["options_shown"]
             for s in ("zero_shot", "few_shot", "chain_of_thought")}
    assert shown["zero_shot"] == shown["few_shot"] == shown["chain_of_thought"]


def test_strategies_differ_only_in_tested_parts(templates):
    z = build_prompt(NUM, "zero_shot", 101, templates)["user"]
    f = build_prompt(NUM, "few_shot", 101, templates, EX_NUM)["user"]
    c = build_prompt(NUM, "chain_of_thought", 101, templates)["user"]
    # zero-shot vs chain-of-thought: identical except the final instruction line
    assert z.splitlines()[:-1] == c.splitlines()[:-1] and z.splitlines()[-1] != c.splitlines()[-1]
    # zero-shot vs few-shot: removing the examples block from few-shot gives zero-shot
    block = f.split("\n\n", 1)[1].rsplit("\n\nQuestion:", 1)[0]
    assert f.replace(block + "\n\n", "", 1) == z


def test_few_shot_has_three_examples_with_answers(templates):
    p = build_prompt(NUM, "few_shot", 101, templates, EX_NUM)
    assert len(p["exemplar_ids"]) == 3 and p["user"].count("Answer: ") == 4   # 3 examples + format line


def test_no_gold_leak_in_zero_shot(templates):
    p = build_prompt(NUM, "zero_shot", 101, templates)
    assert "Answer: 4" not in p["user"] and p["gold"] == "4"


def test_exemplar_order_changes_with_seed(templates):
    orders = {tuple(build_prompt(NUM, "few_shot", s, templates, EX_NUM)["exemplar_ids"]) for s in range(100, 120)}
    assert len(orders) > 1


def test_task_line_lists_correct_letters(templates):
    five = dict(MC, options=["a", "b", "c", "d", "ulna"])
    assert "A, B, C, D or E" in build_prompt(five, "zero_shot", 101, templates)["user"]
    assert "A, B, C or D" in build_prompt(MC, "zero_shot", 101, templates)["user"]


def test_raw_wrapper_exact_format():
    assert wrap_llama3("S", "U") == ("<|start_header_id|>system<|end_header_id|>\n\nS<|eot_id|>"
                                     "<|start_header_id|>user<|end_header_id|>\n\nU<|eot_id|>"
                                     "<|start_header_id|>assistant<|end_header_id|>\n\n")


def test_windows_line_endings_do_not_change_template(tmp_path):
    (tmp_path / "t.txt").write_bytes(b"line1\r\n\r\nline2\r\n")
    assert read_template(tmp_path / "t.txt") == "line1\n\nline2"
