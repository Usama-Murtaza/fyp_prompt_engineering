"""The full factorial design and its randomised run schedule (proposal 2.6.7, 2.8; decision 7).

  - 12 treatments = 3 strategies x 2 temperatures x 2 model sizes, numbered as in Table 2.2.
  - One BATCH = one treatment x one replication x one benchmark (all frozen items of that benchmark).
  - Batches are executed in a random order drawn from a fixed seed (decision 7: randomisation at
    batch level, because switching models costs a reload of 11-30 s).
  - Main experiment (decision 16): replications are run as sequential blocks, each internally
    randomised, so an interruption leaves complete replications (Montgomery's blocking of replicates).
  - The schedule is written to a CSV file BEFORE anything runs and is never silently overwritten.
"""
import csv
import random
from pathlib import Path

STRATEGIES = ("zero_shot", "few_shot", "chain_of_thought")
MODEL_SIZES = ("small", "large")
SCHEDULE_COLUMNS = ["order", "batch_key", "benchmark", "replication", "replication_seed", "treatment_id",
                    "prompting_strategy", "temperature", "model_size", "model_tag", "num_predict", "n_items"]


def treatments(temperatures=(0.0, 0.8)) -> list:
    """The 12 treatment combinations in Table 2.2 order (strategy, then temperature, then size)."""
    out, tid = [], 1
    for strategy in STRATEGIES:
        for temperature in temperatures:
            for size in MODEL_SIZES:
                out.append({"treatment_id": tid, "prompting_strategy": strategy,
                            "temperature": float(temperature), "model_size": size})
                tid += 1
    return out


def build_schedule(benchmarks, replication_seeds: dict, model_cfg: dict, n_items: dict, seed_label: str,
                   block_by_replication: bool = False) -> list:
    """All batches, shuffled reproducibly. replication_seeds: {1: 101, 2: 202, 3: 303}.

    block_by_replication=True (decision 16): replication 1's batches run first (in random order),
    then replication 2's, then replication 3's, so stopping early leaves complete replications.
    """
    batches = []
    for bench in benchmarks:
        for rep, rep_seed in replication_seeds.items():
            for t in treatments(model_cfg["temperatures"]):
                batches.append({
                    "batch_key": f"{bench}|rep{rep}|T{t['treatment_id']:02d}",
                    "benchmark": bench, "replication": rep, "replication_seed": rep_seed,
                    **t,
                    "model_tag": model_cfg["models"][t["model_size"]]["tag"],
                    "num_predict": model_cfg["generation"]["num_predict"][t["prompting_strategy"]],
                    "n_items": n_items[bench],
                })
    batches.sort(key=lambda b: b["batch_key"])          # starting order cannot affect the shuffle
    if block_by_replication:
        ordered = []
        for rep in sorted(replication_seeds):
            block = [b for b in batches if b["replication"] == rep]
            random.Random(f"{seed_label}-rep{rep}").shuffle(block)
            ordered.extend(block)
        batches = ordered
    else:
        random.Random(seed_label).shuffle(batches)
    for i, b in enumerate(batches, start=1):
        b["order"] = i
    return [{c: b[c] for c in SCHEDULE_COLUMNS} for b in batches]


def write_schedule(path: Path, schedule: list):
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"{path} already exists; a schedule is never overwritten")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=SCHEDULE_COLUMNS)
        w.writeheader()
        w.writerows(schedule)


def read_schedule(path: Path) -> list:
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in ("order", "replication", "replication_seed", "treatment_id", "num_predict", "n_items"):
            r[k] = int(r[k])
        r["temperature"] = float(r["temperature"])
    return sorted(rows, key=lambda r: r["order"])
