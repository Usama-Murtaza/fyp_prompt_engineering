"""Stage 9: run the MAIN experiment (proposal 2.6.7): 600 frozen items x 12 treatments x 3 replications.

Run from the project folder, with the virtual environment active, browsers closed, laptop plugged in
and sleep disabled:
    python scripts/run_experiment.py --plan        (show the schedule and expected time, run nothing)
    python scripts/run_experiment.py               (run / resume)

Safe to stop with Ctrl+C at any time: every finished query is already saved. Run the same command
again to resume; finished queries are skipped and failed ones are retried.
Optional: --max-hours 8 stops cleanly before starting any batch after 8 hours (e.g. for overnight runs).
"""
import argparse
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from src.experiment_design import build_schedule, read_schedule, write_schedule  # noqa: E402
from src.logger import ResultLogger  # noqa: E402
from src.ollama_client import OllamaClient, load_model_config  # noqa: E402
from src.prompt_builder import load_exemplars, load_templates  # noqa: E402
from src.runner import OllamaAdmin, Runner  # noqa: E402

BENCHMARKS = ("mmlu", "gsm8k", "commonsenseqa")
SCHEDULE_PATH = PROJECT_ROOT / "config" / "run_schedule.csv"
RESULTS_DIR = PROJECT_ROOT / "results" / "raw"
PILOT_REPORT_HOURS = {  # measured in the pilot for the FULL experiment (reports/pilot_report.md), by strategy and size
    ("chain_of_thought", "large"): 26.6, ("chain_of_thought", "small"): 5.8,
    ("few_shot", "large"): 5.4, ("few_shot", "small"): 0.7,
    ("zero_shot", "large"): 0.9, ("zero_shot", "small"): 0.3,
}


def load_items(kind: str) -> dict:
    items = {}
    for b in BENCHMARKS:
        with open(PROJECT_ROOT / "data" / "processed" / f"{b}_{kind}.jsonl", encoding="utf-8") as f:
            items[b] = [json.loads(line) for line in f]
    return items


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", action="store_true", help="show the schedule and expected time; run nothing")
    ap.add_argument("--max-hours", type=float, default=None)
    args = ap.parse_args()

    exp_cfg = yaml.safe_load((PROJECT_ROOT / "config" / "experiment_config.yaml").read_text(encoding="utf-8"))
    model_cfg = load_model_config()
    items = load_items("main")
    n_items = {b: len(items[b]) for b in BENCHMARKS}
    if set(n_items.values()) != {exp_cfg["sample_size_per_benchmark"]}:
        print(f"STOP: frozen items {n_items} do not match sample_size_per_benchmark in the config.")
        return 1

    if not SCHEDULE_PATH.exists():
        reps = dict(enumerate(exp_cfg["seeds"]["replications"], start=1))
        schedule = build_schedule(BENCHMARKS, reps, model_cfg, n_items,
                                  seed_label=f"{exp_cfg['seeds']['sampling']}-main-schedule",
                                  block_by_replication=True)
        write_schedule(SCHEDULE_PATH, schedule)
        print(f"Created and froze the main schedule: {SCHEDULE_PATH}")
    schedule = read_schedule(SCHEDULE_PATH)

    queries = sum(b["n_items"] for b in schedule)
    per_rep = Counter(b["replication"] for b in schedule)
    print(f"Main schedule: {len(schedule)} batches, {queries} queries; batches per replication {dict(per_rep)}")
    total_h = sum(PILOT_REPORT_HOURS.values()) + 0.3
    print(f"Expected running time (from the pilot): ~{total_h:.0f} h in total, ~{total_h / 3:.0f} h per replication")
    print("First 8 batches:")
    for b in schedule[:8]:
        print(f"  {b['order']:>3} {b['batch_key']:<26} {b['prompting_strategy']:<16} T={b['temperature']} {b['model_size']}")
    if args.plan:
        return 0

    client = OllamaClient(model_cfg)
    admin = OllamaAdmin(model_cfg["ollama_url"])
    logger = ResultLogger(RESULTS_DIR, "main_results")
    run_id = "main-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    runner = Runner(client, admin, logger, load_templates(), items,
                    {b: load_exemplars(b) for b in BENCHMARKS}, run_id, RESULTS_DIR / "main_batches.jsonl")
    print(f"\nMAIN EXPERIMENT run_id={run_id}  (Ctrl+C is safe; rerun to resume)")
    try:
        runner.run(schedule, max_seconds=None if args.max_hours is None else args.max_hours * 3600)
    except KeyboardInterrupt:
        print("\nStopped by you. Every finished query is saved. Run the same command again to resume.")
        return 130
    print("\nSession finished. Check completeness with:  python scripts/check_progress.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
