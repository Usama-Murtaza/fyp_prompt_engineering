"""Tests for src/logger.py. Run with:  python -m pytest"""
import csv
import json

import pytest

from src.logger import COLUMNS, ResultLogger, build_row, make_observation_id
from src.ollama_client import GenerationResult

PROMPT = {"benchmark": "gsm8k", "item_id": "gsm8k-test-0001", "subject": None, "strategy": "zero_shot",
          "replication_seed": 101, "gold": "18", "raw_prompt": "RAW", "answer_type": "numeric"}
TREAT = {"replication": 1, "temperature": 0.0, "model_size": "small", "model_tag": "llama3.2:3b-instruct-q4_K_M"}


def ok_result():
    return GenerationResult(ok=True, model_requested=TREAT["model_tag"], model_reported=TREAT["model_tag"],
                            response_text="Answer: 18", done_reason="stop", prompt_tokens=80, generated_tokens=4,
                            total_duration_s=1.2, wall_clock_s=1.3, attempts=1, error_status="ok",
                            timestamp_utc="2026-11-18T19:00:00+00:00")


def test_observation_id_is_stable_and_unique_per_design_cell():
    a = make_observation_id("gsm8k", "x", 1, "zero_shot", 0.0, "small")
    assert a == "gsm8k|x|rep1|zero_shot|t0.0|small"
    assert a != make_observation_id("gsm8k", "x", 1, "zero_shot", 0.8, "small")


def test_row_has_all_columns_and_values():
    row = build_row(PROMPT, ok_result(), TREAT, "run-1", ("18", "ok", 1))
    assert list(row) == COLUMNS
    assert row["correctness"] == 1 and row["latency_seconds"] == 1.3 and row["generated_tokens"] == 4


def test_failed_query_is_missing_not_wrong():
    failed = GenerationResult(ok=False, model_requested=TREAT["model_tag"], attempts=4, error_status="timeout")
    row = build_row(PROMPT, failed, TREAT, "run-1", None)
    assert row["correctness"] is None and row["parse_status"] == "not_parsed" and row["error_status"] == "timeout"


def test_logger_writes_csv_and_raw_and_supports_resume(tmp_path):
    log = ResultLogger(tmp_path, "pilot")
    good = build_row(PROMPT, ok_result(), TREAT, "run-1", ("18", "ok", 1))
    failed = build_row(dict(PROMPT, item_id="gsm8k-test-0002"),
                       GenerationResult(ok=False, model_requested="m", error_status="timeout"), TREAT, "run-1", None)
    log.log(good, "Answer: 18")
    log.log(failed, None)

    with open(log.csv_path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert [r["correctness"] for r in rows] == ["1", ""]
    raw = [json.loads(line) for line in open(log.raw_path, encoding="utf-8")]
    assert raw[0]["response"] == "Answer: 18" and "raw_prompt" not in raw[0]

    again = ResultLogger(tmp_path, "pilot")                    # reopening = resuming
    assert again.completed_ids() == {good["observation_id"]}   # failed one will be retried


def test_logger_refuses_file_with_different_columns(tmp_path):
    (tmp_path / "pilot.csv").write_text("some,other,header\r\n", encoding="utf-8")
    with pytest.raises(ValueError):
        ResultLogger(tmp_path, "pilot")
