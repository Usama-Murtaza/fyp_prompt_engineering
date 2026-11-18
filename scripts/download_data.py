"""Stage 4 step 1: download the three benchmarks at a pinned revision and record what was downloaded.

Run from the project folder, with the virtual environment active:
    python scripts/download_data.py
"""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml
from datasets import load_dataset
from huggingface_hub import HfApi

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_FILE = PROJECT_ROOT / "config" / "experiment_config.yaml"
RAW_DIR = PROJECT_ROOT / "data" / "raw"
VERSION_RECORD = PROJECT_ROOT / "data" / "manifests" / "dataset_versions.json"


def count_empty(values) -> int:
    """Count labels that are missing or blank (0 is a valid MMLU label, so it is not empty)."""
    return sum(1 for v in values if v is None or str(v).strip() == "")


def main() -> int:
    config = yaml.safe_load(CONFIG_FILE.read_text(encoding="utf-8"))
    api = HfApi()
    record = {"downloaded_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "datasets": {}}

    for name, spec in config["datasets"].items():
        repo, subset = spec["hf_repo"], spec.get("hf_config")
        print(f"\n=== {name}: {repo} (config={subset}) ===")

        # 1. Ask the Hub for the current revision hash, then download exactly that revision
        revision = api.dataset_info(repo).sha
        print(f"Pinned revision: {revision}")
        entry = {"hf_repo": repo, "hf_config": subset, "revision": revision, "splits": {}}

        out_dir = RAW_DIR / name
        out_dir.mkdir(parents=True, exist_ok=True)
        for split in spec["splits_to_download"]:
            ds = load_dataset(repo, subset, split=split, revision=revision)

            # 2. Save a local copy (one JSON object per line)
            out_file = out_dir / f"{split}.jsonl"
            ds.to_json(str(out_file), lines=True)

            # 3. Record size, columns and how many answers are missing
            empty = count_empty(ds[spec["label_column"]])
            entry["splits"][split] = {"rows": ds.num_rows, "columns": ds.column_names,
                                      "empty_labels": empty,
                                      "file": out_file.relative_to(PROJECT_ROOT).as_posix()}
            print(f"  {split:<11} rows={ds.num_rows:<6} empty_labels={empty:<5} columns={ds.column_names}")

        # 4. Show one evaluation item so we can inspect the format
        eval_ds = load_dataset(repo, subset, split=spec["eval_split"], revision=revision)
        print("  example eval item:", json.dumps(eval_ds[0], ensure_ascii=False)[:500])
        record["datasets"][name] = entry

    VERSION_RECORD.parent.mkdir(parents=True, exist_ok=True)
    VERSION_RECORD.write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(f"\nSaved version record: {VERSION_RECORD}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
