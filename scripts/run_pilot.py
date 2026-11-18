"""Stage 8: run the PILOT (proposal 2.12, phase 3): 30 pilot items x 12 treatments x replication 1.

Run from the project folder, with the virtual environment active, browsers closed, laptop plugged in:
    python scripts/run_pilot.py

Safe to stop with Ctrl+C at any time: every finished query is already saved. Run the same command
again to resume; finished queries are skipped and failed ones are retried.

Dry run without any model (checks the pipeline only, answers are fake):
    python scripts/run_pilot.py --fake --out-dir <some scratch folder>
"""
import argparse
import csv
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from src.experiment_design import build_schedule, read_schedule, write_schedule  # noqa: E402
from src.logger import ResultLogger  # noqa: E402
from src.ollama_client import OllamaClient, load_model_config  # noqa: E402
from src.prompt_builder import load_exemplars, load_templates  # noqa: E402
from src.runner import FakeOllama, OllamaAdmin, Runner  # noqa: E402

BENCHMARKS = ("mmlu", "gsm8k", "commonsenseqa")


def load_items(kind: str) -> dict:
    items = {}
    for b in BENCHMARKS:
        with open(PROJECT_ROOT / "data" / "processed" / f"{b}_{kind}.jsonl", encoding="utf-8") as f:
            items[b] = [json.loads(line) for line in f]
    return items


def summarise(csv_path: Path):
    """Print a quick per-condition summary of the pilot (full pilot report comes next)."""
    groups = defaultdict(list)
    with open(csv_path, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            groups[(r["benchmark"], r["prompting_strategy"], r["model_size"], r["temperature"])].append(r)
    print(f"\n{'benchmark':<14}{'strategy':<17}{'size':<6}{'temp':<5}{'n':>3}{'err':>4}{'parsed':>7}"
          f"{'acc':>6}{'cut':>4}{'mean_s':>8}{'mean_tok':>9}")
    for key in sorted(groups):
        rows = groups[key]
        ok = [r for r in rows if r["error_status"] == "ok"]
        parsed = sum(r["parse_status"] == "ok" for r in ok)
        acc = sum(int(r["correctness"]) for r in ok) / len(ok) if ok else float("nan")
        cut = sum(r["done_reason"] == "length" for r in ok)
        mean_s = sum(float(r["latency_seconds"]) for r in ok) / len(ok) if ok else float("nan")
        mean_t = sum(int(r["generated_tokens"]) for r in ok) / len(ok) if ok else float("nan")
        print(f"{key[0]:<14}{key[1]:<17}{key[2]:<6}{key[3]:<5}{len(rows):>3}{len(rows) - len(ok):>4}"
              f"{parsed:>4}/{len(ok):<2}{acc:>6.2f}{cut:>4}{mean_s:>8.2f}{mean_t:>9.1f}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fake", action="store_true", help="use a fake model (pipeline check only)")
    ap.add_argument("--out-dir", default=str(PROJECT_ROOT / "results" / "pilot"))
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    if args.fake and out_dir.resolve() == (PROJECT_ROOT / "results" / "pilot").resolve():
        print("STOP: --fake must write to a scratch folder, never to results/pilot.")
        return 1

    exp_cfg = yaml.safe_load((PROJECT_ROOT / "config" / "experiment_config.yaml").read_text(encoding="utf-8"))
    model_cfg = load_model_config()
    items = load_items("pilot")
    exemplars = {b: load_exemplars(b) for b in BENCHMARKS}
    templates = load_templates()

    schedule_path = out_dir / "pilot_schedule.csv"
    if not schedule_path.exists():
        rep_seeds = {1: exp_cfg["seeds"]["replications"][0]}          # pilot uses replication 1 only
        schedule = build_schedule(BENCHMARKS, rep_seeds, model_cfg, {b: len(items[b]) for b in BENCHMARKS},
                                  seed_label=f"{exp_cfg['seeds']['sampling']}-pilot-schedule")
        write_schedule(schedule_path, schedule)
        print(f"Created pilot schedule: {schedule_path}")
    schedule = read_schedule(schedule_path)

    client = FakeOllama() if args.fake else OllamaClient(model_cfg)
    admin = client if args.fake else OllamaAdmin(model_cfg["ollama_url"])
    logger = ResultLogger(out_dir, "pilot_results")
    run_id = "pilot-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    runner = Runner(client, admin, logger, templates, items, exemplars, run_id, out_dir / "pilot_batches.jsonl")

    print(f"PILOT {'(FAKE MODEL - pipeline check only)' if args.fake else ''} run_id={run_id}")
    try:
        stats = runner.run(schedule)
    except KeyboardInterrupt:
        print("\nStopped by you. Every finished query is saved. Run the same command again to resume.")
        return 130
    print(f"\nFinished: {stats['new']} new queries, {stats['errors']} errors, {stats['elapsed_s'] / 60:.1f} minutes.")
    summarise(logger.csv_path)
    print(f"\nResults: {logger.csv_path}\nRaw responses: {logger.raw_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
