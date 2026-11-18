"""Tidy result logging: one CSV row per model query, plus raw responses in a separate file.

The raw file stores the full model response and the SHA-256 of the exact prompt; the prompt
itself can be rebuilt exactly from the frozen data, the code and the seed (and checked against
that fingerprint), which keeps the files small enough for GitHub.

Each row is written and flushed to disk immediately, so a crash or power cut loses at most
the query that was in progress. The observation_id is a fixed key built from the design
factors, so an interrupted run can be resumed without repeating or duplicating work.

Missing data is kept apart from wrong answers:
  error_status != "ok"  -> the query failed (timeout etc.); correctness is left EMPTY
  error_status == "ok"  -> the model answered; correctness is 1 or 0 (unparseable = 0)
"""
import csv
import hashlib
import io
import json
import os
from pathlib import Path

COLUMNS = [
    "observation_id", "run_id", "benchmark", "item_id", "subject", "replication", "random_seed",
    "prompting_strategy", "temperature", "model_name", "model_size",
    "gold_answer", "predicted_answer", "parse_status", "correctness",
    "latency_seconds", "total_duration_s", "load_duration_s", "prompt_eval_duration_s", "eval_duration_s",
    "prompt_tokens", "generated_tokens", "done_reason", "attempts", "error_status",
    "prompt_sha256", "timestamp",
]


def make_observation_id(benchmark, item_id, replication, strategy, temperature, model_size) -> str:
    return f"{benchmark}|{item_id}|rep{replication}|{strategy}|t{float(temperature):.1f}|{model_size}"


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def build_row(prompt: dict, result, treatment: dict, run_id: str, parsed) -> dict:
    """Combine the prompt, the Ollama result and the parse into one CSV row.

    treatment: {"replication": 1, "temperature": 0.0, "model_size": "small", "model_tag": "..."}
    parsed: (predicted, parse_status, correct) from scoring.parse_and_score, or None if the query failed.
    """
    obs_id = make_observation_id(prompt["benchmark"], prompt["item_id"], treatment["replication"],
                                 prompt["strategy"], treatment["temperature"], treatment["model_size"])
    ok = result.error_status == "ok"
    predicted, parse_status, correct = parsed if (ok and parsed) else (None, "not_parsed", None)
    return {
        "observation_id": obs_id, "run_id": run_id,
        "benchmark": prompt["benchmark"], "item_id": prompt["item_id"], "subject": prompt.get("subject"),
        "replication": treatment["replication"], "random_seed": prompt["replication_seed"],
        "prompting_strategy": prompt["strategy"], "temperature": treatment["temperature"],
        "model_name": treatment["model_tag"], "model_size": treatment["model_size"],
        "gold_answer": prompt["gold"], "predicted_answer": predicted, "parse_status": parse_status,
        "correctness": correct if ok else None,
        "latency_seconds": result.wall_clock_s, "total_duration_s": result.total_duration_s,
        "load_duration_s": result.load_duration_s, "prompt_eval_duration_s": result.prompt_eval_duration_s,
        "eval_duration_s": result.eval_duration_s, "prompt_tokens": result.prompt_tokens,
        "generated_tokens": result.generated_tokens, "done_reason": result.done_reason,
        "attempts": result.attempts, "error_status": result.error_status,
        "prompt_sha256": sha256_text(prompt["raw_prompt"]), "timestamp": result.timestamp_utc,
    }


def _durable_append(path: Path, text: str):
    with open(path, "a", encoding="utf-8", newline="") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())


class ResultLogger:
    """Append rows to <name>.csv and raw responses to <name>_raw.jsonl in a results folder."""

    def __init__(self, folder: Path, name: str):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.csv_path = self.folder / f"{name}.csv"
        self.raw_path = self.folder / f"{name}_raw.jsonl"
        if not self.csv_path.exists():
            _durable_append(self.csv_path, ",".join(COLUMNS) + "\r\n")
        else:
            with open(self.csv_path, encoding="utf-8", newline="") as f:
                header = next(csv.reader(f), [])
            if header != COLUMNS:
                raise ValueError(f"{self.csv_path} has different columns; refusing to append")

    def completed_ids(self) -> set:
        """observation_ids already logged successfully (failed queries are retried on resume)."""
        with open(self.csv_path, encoding="utf-8", newline="") as f:
            return {r["observation_id"] for r in csv.DictReader(f) if r["error_status"] == "ok"}

    def log(self, row: dict, response_text):
        """Write the raw response first, then the CSV row (the CSV row marks the query as done)."""
        buf = io.StringIO()
        csv.writer(buf, lineterminator="\r\n").writerow(["" if row[c] is None else row[c] for c in COLUMNS])
        _durable_append(self.raw_path, json.dumps({
            "observation_id": row["observation_id"], "prompt_sha256": row["prompt_sha256"],
            "response": response_text,
        }, ensure_ascii=False) + "\n")
        _durable_append(self.csv_path, buf.getvalue())
