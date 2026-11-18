"""Tests for src/runner.py with a fake model. Run with:  python -m pytest"""
import csv

from src.experiment_design import build_schedule
from src.logger import ResultLogger
from src.prompt_builder import load_templates
from src.runner import FakeOllama, Runner

MODEL_CFG = {"temperatures": [0.0, 0.8],
             "models": {"small": {"tag": "small-tag"}, "large": {"tag": "large-tag"}},
             "generation": {"num_predict": {"zero_shot": 256, "few_shot": 256, "chain_of_thought": 512}}}
NUM = [{"benchmark": "gsm8k", "item_id": f"gsm8k-test-000{i}", "subject": None, "question": f"{i}+0?",
        "options": None, "gold_text": None, "gold_number": "0" if i == 0 else str(i)} for i in range(2)]
EX = [{"benchmark": "gsm8k", "item_id": f"gsm8k-train-000{i}", "subject": None, "question": f"{i}+1?",
       "options": None, "gold_text": None, "gold_number": str(i + 1)} for i in range(3)]


def run_once(tmp_path, fake):
    schedule = build_schedule(("gsm8k",), {1: 101}, MODEL_CFG, {"gsm8k": 2}, "t")
    logger = ResultLogger(tmp_path, "r")
    runner = Runner(fake, fake, logger, load_templates(), {"gsm8k": NUM}, {"gsm8k": EX}, "test",
                    tmp_path / "batches.jsonl", out=lambda *_: None)
    return runner.run(schedule), logger


def read(logger):
    with open(logger.csv_path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def test_runs_every_query_once_and_scores_it(tmp_path):
    stats, logger = run_once(tmp_path, FakeOllama())
    rows = read(logger)
    assert stats["new"] == 24 and len(rows) == 24                     # 12 treatments x 2 items
    assert len({r["observation_id"] for r in rows}) == 24
    assert {r["correctness"] for r in rows if r["item_id"] == "gsm8k-test-0000"} == {"1"}   # fake says 0
    assert {r["correctness"] for r in rows if r["item_id"] == "gsm8k-test-0001"} == {"0"}


def test_resume_does_not_duplicate(tmp_path):
    run_once(tmp_path, FakeOllama())
    stats, logger = run_once(tmp_path, FakeOllama())
    assert stats["new"] == 0 and len(read(logger)) == 24


def test_failed_queries_are_retried_on_resume(tmp_path):
    stats, logger = run_once(tmp_path, FakeOllama(fail_first=3))
    assert stats["errors"] == 3
    stats2, logger = run_once(tmp_path, FakeOllama())
    assert stats2["new"] == 3                                          # only the 3 failures
    ok = [r for r in read(logger) if r["error_status"] == "ok"]
    assert len(ok) == 24 and len({r["observation_id"] for r in ok}) == 24


def test_previous_model_is_unloaded_when_model_changes(tmp_path):
    fake = FakeOllama()
    run_once(tmp_path, fake)
    switches = sum(1 for a, b in zip(fake.calls, fake.calls[1:]) if a != b)
    assert len(fake.unloaded) == switches + 1                          # + final unload at the end


def test_time_limit_stops_cleanly_between_batches(tmp_path):
    schedule = build_schedule(("gsm8k",), {1: 101}, MODEL_CFG, {"gsm8k": 2}, "t")
    logger = ResultLogger(tmp_path, "r")
    runner = Runner(FakeOllama(), FakeOllama(), logger, load_templates(), {"gsm8k": NUM}, {"gsm8k": EX},
                    "test", tmp_path / "b.jsonl", out=lambda *_: None)
    stats = runner.run(schedule, max_seconds=-1)          # limit already passed: first batch still runs
    assert stats["new"] == 2 and len(read(logger)) == 2  # ...then it stops before batch 2
