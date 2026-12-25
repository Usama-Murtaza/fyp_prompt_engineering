"""Tests for Experiment 2 (number of few-shot examples). Uses the real frozen data files."""
import pytest

from src.exp2_design import (K_LEVELS, build_exp2_schedule, build_prompt_exp2, chosen_examples,
                             k_from_label, load_exp2_exemplars, strategy_label, treatments)
from src.logger import sha256_text
from src.prompt_builder import build_prompt, load_exemplars, load_templates
import json

from src.prompt_builder import PROCESSED_DIR


def load_items(benchmark, kind):
    with open(PROCESSED_DIR / f"{benchmark}_{kind}.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f]

SEEDS = (101, 202, 303)


@pytest.fixture(scope="module")
def setup():
    return load_templates(), load_exp2_exemplars(), load_exemplars("mmlu"), load_items("mmlu", "main")


def test_labels_round_trip():
    assert [k_from_label(strategy_label(k)) for k in K_LEVELS] == list(K_LEVELS)
    with pytest.raises(ValueError):
        k_from_label("few_shot")
    with pytest.raises(ValueError):
        k_from_label("fewshot_k2")


def test_extra_examples_are_frozen_two_per_subject(setup):
    _, ex, pool3, _ = setup
    assert set(ex["extra"]) == set(pool3)
    assert all(len(v) == 2 for v in ex["extra"].values())
    ids3 = {e["item_id"] for v in pool3.values() for e in v}
    assert not ids3 & {e["item_id"] for v in ex["extra"].values() for e in v}


def test_k0_and_k3_are_byte_identical_to_experiment_1(setup):
    templates, ex, pool3, items = setup
    for item in items[:40]:
        for seed in SEEDS:
            k0 = build_prompt_exp2(item, "fewshot_k0", seed, templates, ex)
            k3 = build_prompt_exp2(item, "fewshot_k3", seed, templates, ex)
            assert k0["raw_prompt"] == build_prompt(item, "zero_shot", seed, templates)["raw_prompt"]
            assert k3["raw_prompt"] == build_prompt(item, "few_shot", seed, templates, pool3)["raw_prompt"]


def test_example_sets_are_nested_and_headed_correctly(setup):
    templates, ex, _, items = setup
    for item in items[:40]:
        for seed in SEEDS:
            s1 = [e["item_id"] for e in chosen_examples(item, 1, seed, ex)]
            s3 = [e["item_id"] for e in chosen_examples(item, 3, seed, ex)]
            s5 = [e["item_id"] for e in chosen_examples(item, 5, seed, ex)]
            assert len(s1) == 1 and len(set(s3)) == 3 and len(set(s5)) == 5
            assert set(s1) <= set(s3) <= set(s5)
            p1 = build_prompt_exp2(item, "fewshot_k1", seed, templates, ex)
            p5 = build_prompt_exp2(item, "fewshot_k5", seed, templates, ex)
            assert "Here is one example with its answer:" in p1["user"] and p1["exemplar_ids"] == s1
            assert "Here are five examples with their answers:" in p5["user"] and p5["exemplar_ids"] == s5
            assert p1["user"].count("\nAnswer: ") == 1 and p5["user"].count("\nAnswer: ") == 5
            assert p1["gold"] == p5["gold"] == build_prompt(item, "zero_shot", seed, templates)["gold"]


def test_prompts_are_deterministic(setup):
    templates, ex, _, items = setup
    a = [sha256_text(build_prompt_exp2(it, "fewshot_k5", 202, templates, ex)["raw_prompt"]) for it in items[:20]]
    b = [sha256_text(build_prompt_exp2(it, "fewshot_k5", 202, templates, ex)["raw_prompt"]) for it in items[:20]]
    assert a == b


def test_schedule_shape():
    cfg = {"models": {"small": {"tag": "s"}, "large": {"tag": "l"}},
           "generation": {"num_predict": {"few_shot": 256}}}
    sched = build_exp2_schedule({1: 101, 2: 202, 3: 303}, cfg, 200, seed_label="x")
    assert len(treatments()) == 8 and len(sched) == 24
    assert sum(b["n_items"] for b in sched) == 4800
    assert [b["replication"] for b in sched] == [1] * 8 + [2] * 8 + [3] * 8      # replication blocks
    assert {b["temperature"] for b in sched} == {0.0}
    assert len({b["batch_key"] for b in sched}) == 24
    assert sched == build_exp2_schedule({1: 101, 2: 202, 3: 303}, cfg, 200, seed_label="x")


def test_exp2_analysis_degrees_of_freedom():
    """Two-way ANOVA on synthetic cells (not experimental data): df must match the design."""
    import importlib.util

    import numpy as np
    import pandas as pd
    spec = importlib.util.spec_from_file_location("analyse_exp2", PROCESSED_DIR.parents[1] / "scripts" / "analyse_exp2.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    rng = np.random.default_rng(0)
    c = pd.DataFrame([{"k": k, "model_size": z, "replication": r, "accuracy": 0.5 + rng.normal(0, 0.02)}
                      for k in K_LEVELS for z in ("small", "large") for r in (1, 2, 3)])
    table, checks = mod.two_way_anova(c)
    df = table.set_index("term")["df"]
    assert (df["Number of examples (k)"], df["Model size"], df["k x model size"], df["Residual"]) == (3, 1, 3, 14)
    assert 0 <= checks["shapiro_p"] <= 1
