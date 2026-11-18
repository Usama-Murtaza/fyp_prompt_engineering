"""Stage 4 step 2b: draw and FREEZE the evaluation sample, pilot items and few-shot exemplars.

Run from the project folder, with the virtual environment active:
    python scripts/prepare_data.py

Decisions implemented (see the research log):
  - CommonsenseQA evaluation items come from the validation split (deviation 1).
  - Few-shot exemplars show question + final answer only (decision 9).
  - MMLU exemplars: 3 from the same subject's dev split; GSM8K and CommonsenseQA:
    one fixed set of 3 from the train split (decision 10).
  - Pilot items: drawn from the evaluation split but never from the main sample (decision 11).
  - Answer options are stored in their ORIGINAL order; they are shuffled later, per
    replication, when prompts are built (decision 2).

The script refuses to overwrite an existing frozen sample unless you pass --force.
"""
import argparse
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from src.preprocessing import PREPARERS  # noqa: E402
from src.sampling import make_rng, stratified_sample, uniform_sample  # noqa: E402


def load_split(name, split, raw_dir):
    """Read data/raw/<name>/<split>.jsonl and return (valid items, exclusion counts)."""
    items, excluded = [], Counter()
    with open(raw_dir / name / f"{split}.jsonl", encoding="utf-8") as f:
        for index, line in enumerate(f):
            item, reason = PREPARERS[name](json.loads(line), index, split)
            if item is None:
                excluded[reason] += 1
            else:
                items.append(item)
    return items, dict(excluded)


def write_jsonl(path, items):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")


def write_id_csv(path, items):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["position", "item_id", "source_split", "source_index", "subject"])
        for pos, it in enumerate(items):
            w.writerow([pos, it["item_id"], it["source_split"], it["source_index"], it["subject"]])


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--force", action="store_true", help="overwrite an existing frozen sample")
    parser.add_argument("--out-root", default=str(PROJECT_ROOT),
                        help="folder that receives data/processed and data/manifests (for dry runs)")
    args = parser.parse_args()

    config = yaml.safe_load((PROJECT_ROOT / "config" / "experiment_config.yaml").read_text(encoding="utf-8"))
    seed = config["seeds"]["sampling"]
    n_main = config["sample_size_per_benchmark"]
    n_pilot = config.get("pilot_items_per_benchmark", 10)
    k = config["n_fewshot_examples"]

    raw_dir = PROJECT_ROOT / "data" / "raw"
    out_root = Path(args.out_root)
    processed_dir = out_root / "data" / "processed"
    manifest_dir = out_root / "data" / "manifests"
    processed_dir.mkdir(parents=True, exist_ok=True)
    manifest_dir.mkdir(parents=True, exist_ok=True)

    report_file = manifest_dir / "sampling_report.json"
    if report_file.exists() and not args.force:
        print(f"STOP: a frozen sample already exists ({report_file}). Nothing was changed.")
        print("Re-sampling would break the 'frozen before experimentation' rule. Use --force only if Claude and your log agree.")
        return 1

    versions = json.loads((PROJECT_ROOT / "data" / "manifests" / "dataset_versions.json").read_text(encoding="utf-8"))
    report = {"created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "sampling_seed": seed, "n_main": n_main, "n_pilot": n_pilot, "n_fewshot": k,
              "benchmarks": {}, "files": {}}

    for name, spec in config["datasets"].items():
        print(f"\n=== {name} ===")
        pool, eval_excl = load_split(name, spec["eval_split"], raw_dir)
        ex_pool, ex_excl = load_split(name, spec["exemplar_split"], raw_dir)
        print(f"  eval split '{spec['eval_split']}': {len(pool)} valid, excluded {eval_excl or 'none'}")
        print(f"  exemplar split '{spec['exemplar_split']}': {len(ex_pool)} valid, excluded {ex_excl or 'none'}")

        # 1. Main evaluation sample
        rng = make_rng(seed, f"{name}-main")
        allocation = None
        if spec["sampling"] == "stratified_by_subject":
            main_items, allocation = stratified_sample(pool, n_main, "subject", rng)
        else:
            main_items = uniform_sample(pool, n_main, rng)

        # 2. Pilot items: same split, never in the main sample
        main_ids = {it["item_id"] for it in main_items}
        remaining = [it for it in pool if it["item_id"] not in main_ids]
        pilot_items = uniform_sample(remaining, n_pilot, make_rng(seed, f"{name}-pilot"))

        # 3. Few-shot exemplars (question + final answer only; order is shuffled later per replication)
        if name == "mmlu":
            by_subject = defaultdict(list)
            for it in ex_pool:
                by_subject[it["subject"]].append(it)
            needed = sorted({it["subject"] for it in main_items + pilot_items})
            exemplars = []
            for subject in needed:
                exemplars.extend(uniform_sample(by_subject[subject], k, make_rng(seed, f"mmlu-exemplars-{subject}")))
        else:
            exemplars = uniform_sample(ex_pool, k, make_rng(seed, f"{name}-exemplars"))

        # 4. Leakage checks: no overlap by ID or by question text
        eval_ids = main_ids | {it["item_id"] for it in pilot_items}
        eval_texts = {it["question"] for it in main_items + pilot_items}
        assert len(main_ids) == n_main and not (main_ids & {it["item_id"] for it in pilot_items})
        assert not eval_ids & {it["item_id"] for it in exemplars}, "exemplar ID overlaps evaluation item"
        text_overlap = sorted(it["item_id"] for it in exemplars if it["question"] in eval_texts)
        assert not text_overlap, f"exemplar question text matches an evaluation item: {text_overlap}"

        # 5. Save
        for tag, items in (("main", main_items), ("pilot", pilot_items), ("exemplars", exemplars)):
            jsonl = processed_dir / f"{name}_{tag}.jsonl"
            ids = manifest_dir / f"{name}_{tag}_ids.csv"
            write_jsonl(jsonl, items)
            write_id_csv(ids, items)
            for p in (jsonl, ids):
                report["files"][p.relative_to(out_root).as_posix()] = sha256(p)

        report["benchmarks"][name] = {
            "hf_repo": spec["hf_repo"], "revision": versions["datasets"][name]["revision"],
            "eval_split": spec["eval_split"], "eval_valid": len(pool), "eval_excluded": eval_excl,
            "exemplar_split": spec["exemplar_split"], "exemplar_valid": len(ex_pool), "exemplar_excluded": ex_excl,
            "sampling": spec["sampling"], "n_main": len(main_items), "n_pilot": len(pilot_items),
            "n_exemplars": len(exemplars), "mmlu_subject_allocation": allocation,
        }
        print(f"  main={len(main_items)}  pilot={len(pilot_items)}  exemplars={len(exemplars)}  leakage checks: PASS")
        if allocation:
            print(f"  subjects={len(allocation)}  items per subject: min={min(allocation.values())} max={max(allocation.values())}")
        first = main_items[0]
        print(f"  first main item: {first['item_id']} | {first['question'][:90]!r}")

    report_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nFROZEN. Report with SHA-256 fingerprints of every file: {report_file}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
