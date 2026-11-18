"""Check an experiment's results against its run schedule (brief Phase 9: never call it complete unchecked).

    python scripts/check_progress.py            (main experiment)
    python scripts/check_progress.py --pilot    (pilot)

For every planned observation (batch x frozen item) it reports whether it is done (error_status ok),
failed (logged but with an error, will be retried on the next run) or missing (never run),
broken down by replication. Exit code 0 only when every planned observation is done exactly once.
"""
import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from src.experiment_design import read_schedule  # noqa: E402
from src.logger import make_observation_id  # noqa: E402

BENCHMARKS = ("mmlu", "gsm8k", "commonsenseqa")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true")
    args = ap.parse_args()
    if args.pilot:
        schedule_path = PROJECT_ROOT / "results" / "pilot" / "pilot_schedule.csv"
        results_path = PROJECT_ROOT / "results" / "pilot" / "pilot_results.csv"
        kind = "pilot"
    else:
        schedule_path = PROJECT_ROOT / "config" / "run_schedule.csv"
        results_path = PROJECT_ROOT / "results" / "raw" / "main_results.csv"
        kind = "main"

    schedule = read_schedule(schedule_path)
    items = {}
    for b in BENCHMARKS:
        with open(PROJECT_ROOT / "data" / "processed" / f"{b}_{kind}.jsonl", encoding="utf-8") as f:
            items[b] = [json.loads(line)["item_id"] for line in f]

    planned = {}
    for b in schedule:
        for item_id in items[b["benchmark"]]:
            oid = make_observation_id(b["benchmark"], item_id, b["replication"], b["prompting_strategy"],
                                      b["temperature"], b["model_size"])
            planned[oid] = b

    ok, failed, extra = Counter(), set(), 0
    parse = Counter()
    if results_path.exists():
        with open(results_path, encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                oid = r["observation_id"]
                if oid not in planned:
                    extra += 1
                elif r["error_status"] == "ok":
                    ok[oid] += 1
                    parse[r["parse_status"]] += 1
                else:
                    failed.add(oid)

    by_rep = defaultdict(lambda: Counter())
    for oid, b in planned.items():
        state = "done" if ok[oid] >= 1 else ("failed" if oid in failed else "missing")
        by_rep[b["replication"]][state] += 1
    duplicates = sum(1 for n in ok.values() if n > 1)

    print(f"Schedule: {schedule_path.name}  |  Results: {results_path.name}")
    print(f"{'replication':<12}{'planned':>9}{'done':>8}{'failed':>8}{'missing':>9}")
    for rep in sorted(by_rep):
        c = by_rep[rep]
        print(f"{rep:<12}{sum(c.values()):>9}{c['done']:>8}{c['failed']:>8}{c['missing']:>9}")
    total_done = sum(c["done"] for c in by_rep.values())
    print(f"{'TOTAL':<12}{len(planned):>9}{total_done:>8}"
          f"{sum(c['failed'] for c in by_rep.values()):>8}{sum(c['missing'] for c in by_rep.values()):>9}")
    print(f"Duplicate successful rows: {duplicates} | rows not in the plan: {extra}")
    print(f"Parse status of done queries: {dict(parse)}")
    complete = total_done == len(planned) and duplicates == 0 and extra == 0
    print("COMPLETE: every planned observation done exactly once." if complete else
          f"NOT COMPLETE: {len(planned) - total_done} observations still to do (run the experiment again to resume).")
    return 0 if complete else 1


if __name__ == "__main__":
    sys.exit(main())
