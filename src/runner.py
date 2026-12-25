"""Execute a run schedule batch by batch, logging every query immediately (proposal 2.5.2).

  - Resumable: queries already logged with error_status "ok" are skipped; failed ones are retried.
  - When the model changes between batches, the previous model is unloaded, so each model
    always runs in the same memory state (3B fully on GPU, 8B partly on CPU).
  - After each batch, one line is appended to a batch log: timings, errors and GPU share.
"""
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

from src.logger import build_row, make_observation_id
from src.ollama_client import GenerationResult
from src.prompt_builder import build_prompt
from src.scoring import parse_and_score


class OllamaAdmin:
    """Small helper for model memory management through the Ollama API."""

    def __init__(self, base_url: str):
        self.base = base_url.rstrip("/")

    def unload(self, tag: str):
        requests.post(f"{self.base}/api/generate", json={"model": tag, "keep_alive": 0}, timeout=120)

    def gpu_share(self, tag: str):
        try:
            for m in requests.get(f"{self.base}/api/ps", timeout=30).json().get("models", []):
                if m["name"] == tag and m.get("size"):
                    return round(100 * m.get("size_vram", 0) / m["size"], 1)
        except requests.RequestException:
            return None
        return None


class FakeOllama:
    """Stands in for Ollama in tests and dry runs: always answers 'Answer: A' or 'Answer: 0'."""

    def __init__(self, fail_first=0):
        self.calls, self.unloaded, self.fail_first = [], [], fail_first

    def generate(self, raw_prompt, model_tag, temperature, seed, num_predict) -> GenerationResult:
        self.calls.append(model_tag)
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        if len(self.calls) <= self.fail_first:
            return GenerationResult(ok=False, model_requested=model_tag, attempts=4,
                                    error_status="timeout", timestamp_utc=now)
        text = "Answer: 0" if "<number>" in raw_prompt else "Answer: A"
        return GenerationResult(ok=True, model_requested=model_tag, model_reported=model_tag, response_text=text,
                                done_reason="stop", prompt_tokens=100, generated_tokens=3, total_duration_s=0.01,
                                load_duration_s=0.0, prompt_eval_duration_s=0.0, eval_duration_s=0.01,
                                wall_clock_s=0.01, attempts=1, error_status="ok", timestamp_utc=now)

    def unload(self, tag):
        self.unloaded.append(tag)

    def gpu_share(self, tag):
        return None


class Runner:
    def __init__(self, client, admin, logger, templates, items: dict, exemplars: dict,
                 run_id: str, batch_log: Path, out=print, prompt_fn=build_prompt):
        """prompt_fn: Experiment 1 uses build_prompt (the default); Experiment 2 passes build_prompt_exp2."""
        self.client, self.admin, self.logger = client, admin, logger
        self.templates, self.items, self.exemplars = templates, items, exemplars
        self.run_id, self.batch_log, self.out = run_id, Path(batch_log), out
        self.prompt_fn = prompt_fn

    def run(self, schedule: list, max_seconds: float = None) -> dict:
        """Run every unfinished query. If max_seconds is given, stop cleanly before the first
        batch that would start after that much time (useful for overnight sessions)."""
        completed = self.logger.completed_ids()
        total = sum(b["n_items"] for b in schedule)
        done_before = sum(1 for b in schedule for it in self.items[b["benchmark"]]
                          if self._obs_id(b, it) in completed)
        self.out(f"Schedule: {len(schedule)} batches, {total} queries; already done: {done_before}; "
                 f"to do: {total - done_before}")
        start, new_done, errors_total, prev_tag = time.monotonic(), 0, 0, None

        for b in schedule:
            tag = b["model_tag"]
            todo = [it for it in self.items[b["benchmark"]] if self._obs_id(b, it) not in completed]
            if not todo:
                continue
            if max_seconds is not None and new_done and time.monotonic() - start > max_seconds:
                self.out(f"Time limit reached: stopped cleanly before batch {b['order']}. Run again to continue.")
                break
            if prev_tag and prev_tag != tag:
                self.admin.unload(prev_tag)
            prev_tag = tag

            treatment = {"replication": b["replication"], "temperature": b["temperature"],
                         "model_size": b["model_size"], "model_tag": tag}
            batch_start, batch_errors, batch_times = time.monotonic(), 0, []
            for item in todo:
                prompt = self.prompt_fn(item, b["prompting_strategy"], b["replication_seed"],
                                        self.templates, self.exemplars[b["benchmark"]])
                result = self.client.generate(prompt["raw_prompt"], tag, b["temperature"],
                                              b["replication_seed"], b["num_predict"])
                parsed = parse_and_score(result.response_text, prompt) if result.ok else None
                self.logger.log(build_row(prompt, result, treatment, self.run_id, parsed), result.response_text)
                batch_errors += not result.ok
                if result.wall_clock_s:
                    batch_times.append(result.wall_clock_s)
                new_done += 1

            errors_total += batch_errors
            elapsed = time.monotonic() - start
            remaining = total - done_before - new_done
            eta_h = remaining * (elapsed / new_done) / 3600 if new_done else 0
            gpu = self.admin.gpu_share(tag)
            self._log_batch(b, len(todo), batch_errors, time.monotonic() - batch_start, batch_times, gpu)
            self.out(f"[{b['order']:>3}/{len(schedule)}] {b['batch_key']:<26} {b['prompting_strategy']:<16} "
                     f"T={b['temperature']} {b['model_size']:<5} | {len(todo)} queries, {batch_errors} errors, "
                     f"{time.monotonic() - batch_start:6.1f}s, GPU {gpu}% | done {done_before + new_done}/{total} "
                     f"| ETA {eta_h:.2f} h")

        if prev_tag:
            self.admin.unload(prev_tag)
        return {"total": total, "done_before": done_before, "new": new_done, "errors": errors_total,
                "elapsed_s": time.monotonic() - start}

    def _obs_id(self, b, item) -> str:
        return make_observation_id(b["benchmark"], item["item_id"], b["replication"],
                                   b["prompting_strategy"], b["temperature"], b["model_size"])

    def _log_batch(self, b, n, errors, seconds, times, gpu):
        self.batch_log.parent.mkdir(parents=True, exist_ok=True)
        rec = {"run_id": self.run_id, "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "order": b["order"], "batch_key": b["batch_key"], "model_tag": b["model_tag"],
               "queries": n, "errors": errors, "batch_seconds": round(seconds, 2),
               "mean_query_seconds": round(sum(times) / len(times), 3) if times else None,
               "gpu_percent": gpu}
        with open(self.batch_log, "a", encoding="utf-8", newline="") as f:
            f.write(json.dumps(rec) + "\n")
            f.flush()
            os.fsync(f.fileno())
