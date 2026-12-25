"""Experiment 2: number of few-shot examples (k = 0, 1, 3, 5) x model size, MMLU, temperature 0.0.

Run from the project folder, with the virtual environment active, laptop plugged in, browsers closed:
    python scripts/run_exp2.py --pilot          (10 pilot items x 8 treatments = 80 queries, ~10 min)
    python scripts/run_exp2.py --plan           (show the main schedule and expected time; run nothing)
    python scripts/run_exp2.py                  (main run / resume: 200 items x 8 treatments x 3 reps)
    python scripts/run_exp2.py --status         (is every planned query done exactly once?)
Add --pilot to --status to check the pilot. Optional: --max-hours 3 stops cleanly between batches.

Ctrl+C is safe at any time: every finished query is saved; run the same command again to resume.
Pipeline check without any model:  python scripts/run_exp2.py --pilot --fake --out-dir <scratch folder>
"""
import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from src.exp2_design import BENCHMARK, build_exp2_schedule, build_prompt_exp2, load_exp2_exemplars  # noqa: E402
from src.experiment_design import read_schedule, write_schedule  # noqa: E402
from src.logger import ResultLogger, make_observation_id  # noqa: E402
from src.ollama_client import OllamaClient, load_model_config  # noqa: E402
from src.prompt_builder import load_templates  # noqa: E402
from src.runner import FakeOllama, OllamaAdmin, Runner  # noqa: E402

SECONDS_PER_QUERY = {"small": 0.7, "large": 4.6}   # Experiment 1 few-shot MMLU latencies, for the estimate


def paths(pilot: bool, out_dir: Path):
    if pilot:
        return out_dir / "exp2_pilot_schedule.csv", out_dir, "exp2_pilot_results", "pilot"
    return PROJECT_ROOT / "config" / "exp2_schedule.csv", out_dir, "exp2_results", "main"


def load_items(kind: str) -> list:
    with open(PROJECT_ROOT / "data" / "processed" / f"{BENCHMARK}_{kind}.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def status(schedule, items, results_csv: Path) -> int:
    planned = {make_observation_id(BENCHMARK, it["item_id"], b["replication"], b["prompting_strategy"],
                                   b["temperature"], b["model_size"]): b for b in schedule for it in items}
    ok, failed, extra, parse = Counter(), set(), 0, Counter()
    if results_csv.exists():
        with open(results_csv, encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                oid = r["observation_id"]
                if oid not in planned:
                    extra += 1
                elif r["error_status"] == "ok":
                    ok[oid] += 1
                    parse[r["parse_status"]] += 1
                else:
                    failed.add(oid)
    done = {o for o in ok}
    by_rep = defaultdict(lambda: Counter())
    for oid, b in planned.items():
        state = "done" if oid in done else ("failed" if oid in failed else "missing")
        by_rep[b["replication"]][state] += 1
        by_rep[b["replication"]]["planned"] += 1
    print(f"Results: {results_csv}")
    print(f"{'replication':<12}{'planned':>8}{'done':>8}{'failed':>8}{'missing':>8}")
    for rep in sorted(by_rep):
        c = by_rep[rep]
        print(f"{rep:<12}{c['planned']:>8}{c['done']:>8}{c['failed']:>8}{c['missing']:>8}")
    dupes = sum(1 for n in ok.values() if n > 1)
    print(f"TOTAL planned {len(planned)}, done {len(done)}; duplicates {dupes}; rows not in the plan {extra}")
    print(f"Parse status of done queries: {dict(parse)}")
    complete = len(done) == len(planned) and dupes == 0 and extra == 0
    print("COMPLETE: every planned observation done exactly once." if complete else "NOT complete yet.")
    return 0 if complete else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--fake", action="store_true", help="fake model, pipeline check only")
    ap.add_argument("--max-hours", type=float, default=None)
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()

    default_out = PROJECT_ROOT / "results" / "exp2" / ("pilot" if args.pilot else "raw")
    out_dir = Path(args.out_dir) if args.out_dir else default_out
    if args.fake and out_dir.resolve() == default_out.resolve():
        print("STOP: --fake must write to a scratch folder (--out-dir), never to the real results folder.")
        return 1
    schedule_path, results_dir, name, kind = paths(args.pilot, out_dir)
    if args.fake and not args.pilot:
        schedule_path = out_dir / "exp2_schedule.csv"

    exp_cfg = yaml.safe_load((PROJECT_ROOT / "config" / "experiment_config.yaml").read_text(encoding="utf-8"))
    model_cfg = load_model_config()
    items = load_items(kind)
    if kind == "main" and len(items) != exp_cfg["sample_size_per_benchmark"]:
        print(f"STOP: {len(items)} frozen MMLU items, expected {exp_cfg['sample_size_per_benchmark']}.")
        return 1
    try:
        exemplars = load_exp2_exemplars()
    except FileNotFoundError:
        print("STOP: run  python scripts/prepare_exp2_data.py  first (freezes the extra examples for k = 5).")
        return 1

    if not schedule_path.exists():
        seeds = exp_cfg["seeds"]["replications"]
        reps = {1: seeds[0]} if args.pilot else dict(enumerate(seeds, start=1))
        schedule = build_exp2_schedule(reps, model_cfg, len(items),
                                       seed_label=f"{exp_cfg['seeds']['sampling']}-exp2-{kind}-schedule")
        write_schedule(schedule_path, schedule)
        print(f"Created and froze the schedule: {schedule_path}")
    schedule = read_schedule(schedule_path)

    if args.status:
        return status(schedule, items, results_dir / f"{name}.csv")

    queries = sum(b["n_items"] for b in schedule)
    est_h = sum(b["n_items"] * SECONDS_PER_QUERY[b["model_size"]] for b in schedule) / 3600
    print(f"Experiment 2 {kind}: {len(schedule)} batches, {queries} queries; estimated ~{est_h:.1f} h "
          f"(from Experiment 1 speeds)")
    for b in schedule[:8]:
        print(f"  {b['order']:>3} {b['batch_key']:<32} T={b['temperature']} {b['model_size']}")
    if args.plan:
        return 0

    templates = load_templates()
    if args.fake:
        client = admin = FakeOllama()
    else:
        client, admin = OllamaClient(model_cfg), OllamaAdmin(model_cfg["ollama_url"])
    logger = ResultLogger(results_dir, name)
    run_id = f"exp2-{kind}-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    runner = Runner(client, admin, logger, templates, {BENCHMARK: items}, {BENCHMARK: exemplars},
                    run_id, results_dir / f"{name}_batches.jsonl", prompt_fn=build_prompt_exp2)
    print(f"\nEXPERIMENT 2 ({kind}) run_id={run_id}  (Ctrl+C is safe; rerun to resume)")
    try:
        runner.run(schedule, max_seconds=None if args.max_hours is None else args.max_hours * 3600)
    except KeyboardInterrupt:
        print("\nStopped by you. Every finished query is saved. Run the same command again to resume.")
        return 130
    print(f"\nSession finished. Check completeness with:  python scripts/run_exp2.py --status{' --pilot' if args.pilot else ''}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
