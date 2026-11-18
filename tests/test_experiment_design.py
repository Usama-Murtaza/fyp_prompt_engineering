"""Tests for src/experiment_design.py. Run with:  python -m pytest"""
from collections import Counter

import pytest

from src.experiment_design import build_schedule, read_schedule, treatments, write_schedule

MODEL_CFG = {"temperatures": [0.0, 0.8],
             "models": {"small": {"tag": "s"}, "large": {"tag": "l"}},
             "generation": {"num_predict": {"zero_shot": 256, "few_shot": 256, "chain_of_thought": 512}}}
BENCH = ("mmlu", "gsm8k", "commonsenseqa")
REPS = {1: 101, 2: 202, 3: 303}
N = {"mmlu": 200, "gsm8k": 200, "commonsenseqa": 200}


def test_twelve_treatments_in_table_2_2_order():
    t = treatments()
    assert len(t) == 12
    assert (t[0]["prompting_strategy"], t[0]["temperature"], t[0]["model_size"]) == ("zero_shot", 0.0, "small")
    assert (t[1]["prompting_strategy"], t[1]["temperature"], t[1]["model_size"]) == ("zero_shot", 0.0, "large")
    assert (t[2]["prompting_strategy"], t[2]["temperature"], t[2]["model_size"]) == ("zero_shot", 0.8, "small")
    assert (t[11]["prompting_strategy"], t[11]["temperature"], t[11]["model_size"]) == ("chain_of_thought", 0.8, "large")


def test_full_schedule_has_108_unique_batches_and_21600_queries():
    s = build_schedule(BENCH, REPS, MODEL_CFG, N, "x")
    assert len(s) == 108 and len({b["batch_key"] for b in s}) == 108
    assert sum(b["n_items"] for b in s) == 21600
    assert set(Counter(b["treatment_id"] for b in s).values()) == {9}     # 3 benchmarks x 3 replications
    assert [b["order"] for b in s] == list(range(1, 109))
    assert {b["num_predict"] for b in s if b["prompting_strategy"] == "chain_of_thought"} == {512}


def test_schedule_is_reproducible_and_seed_dependent():
    a = [b["batch_key"] for b in build_schedule(BENCH, REPS, MODEL_CFG, N, "seed-1")]
    b = [b["batch_key"] for b in build_schedule(BENCH, REPS, MODEL_CFG, N, "seed-1")]
    c = [b["batch_key"] for b in build_schedule(BENCH, REPS, MODEL_CFG, N, "seed-2")]
    assert a == b and a != c


def test_schedule_file_round_trip_and_never_overwritten(tmp_path):
    s = build_schedule(BENCH, {1: 101}, MODEL_CFG, N, "x")
    path = tmp_path / "schedule.csv"
    write_schedule(path, s)
    assert read_schedule(path) == s
    with pytest.raises(FileExistsError):
        write_schedule(path, s)


def test_block_by_replication_runs_replications_in_sequence():
    s = build_schedule(BENCH, REPS, MODEL_CFG, N, "main", block_by_replication=True)
    assert [b["replication"] for b in s] == [1] * 36 + [2] * 36 + [3] * 36
    assert len({b["batch_key"] for b in s}) == 108
    again = build_schedule(BENCH, REPS, MODEL_CFG, N, "main", block_by_replication=True)
    assert s == again
    first_block = [b["batch_key"].split("|rep")[0] + str(b["treatment_id"]) for b in s[:36]]
    second_block = [b["batch_key"].split("|rep")[0] + str(b["treatment_id"]) for b in s[36:72]]
    assert first_block != second_block            # each block has its own random order
