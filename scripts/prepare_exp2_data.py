"""Experiment 2, step 1: freeze 2 EXTRA MMLU examples per subject (needed for k = 5).

    python scripts/prepare_exp2_data.py

Experiment 1's frozen files are only read, never changed. The 2 extra examples per subject are the
remaining valid items of that subject's MMLU dev split (dev has 5 per subject; Experiment 1 froze 3).
Where a subject has fewer than 2 valid unused dev items (one dev item was excluded in Experiment 1 for
duplicate options), the shortfall is drawn with a fixed seed from that subject's TEST items that are not
in the evaluation or pilot sample; the leakage checks below still apply.
Writes data/processed/mmlu_exemplars_exp2_extra.jsonl and data/manifests/exp2_exemplars_report.json.
Refuses to run again once the file exists, so the examples cannot change after freezing.
"""
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from src.exp2_design import EXTRA_EXEMPLARS_FILE  # noqa: E402
from src.preprocessing import PREPARERS  # noqa: E402
from src.sampling import make_rng, uniform_sample  # noqa: E402

SEED_LABEL = "exp2-mmlu-extra-exemplars"


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def load_valid(split):
    items = []
    with open(PROJECT_ROOT / "data" / "raw" / "mmlu" / f"{split}.jsonl", encoding="utf-8") as f:
        for index, line in enumerate(f):
            item, _reason = PREPARERS["mmlu"](json.loads(line), index, split)
            if item is not None:
                items.append(item)
    return items


def main() -> int:
    processed = PROJECT_ROOT / "data" / "processed"
    out_file = processed / EXTRA_EXEMPLARS_FILE
    report_file = PROJECT_ROOT / "data" / "manifests" / "exp2_exemplars_report.json"
    if out_file.exists():
        print(f"STOP: {out_file.name} already exists (frozen). Nothing was changed.")
        return 1

    pool3 = read_jsonl(processed / "mmlu_exemplars.jsonl")
    main_items = read_jsonl(processed / "mmlu_main.jsonl")
    pilot_items = read_jsonl(processed / "mmlu_pilot.jsonl")
    dev, test = load_valid("dev"), load_valid("test")
    import yaml
    seed = yaml.safe_load((PROJECT_ROOT / "config" / "experiment_config.yaml").read_text(encoding="utf-8"))["seeds"]["sampling"]

    used = {it["item_id"] for it in pool3}
    eval_ids = {it["item_id"] for it in main_items + pilot_items}
    subjects = sorted({it["subject"] for it in pool3})
    extra, topped_up = [], {}
    for subject in subjects:
        candidates = sorted((it for it in dev if it["subject"] == subject and it["item_id"] not in used),
                            key=lambda it: it["item_id"])
        if len(candidates) > 2:
            print(f"STOP: {subject} has {len(candidates)} unused valid dev items, expected at most 2.")
            return 1
        if len(candidates) < 2:
            spare = [it for it in test if it["subject"] == subject and it["item_id"] not in eval_ids]
            need = 2 - len(candidates)
            picked = uniform_sample(spare, need, make_rng(seed, f"{SEED_LABEL}-{subject}"))
            topped_up[subject] = [it["item_id"] for it in picked]
            candidates += sorted(picked, key=lambda it: it["item_id"])
        extra.extend(candidates)

    # Leakage checks: no overlap with Experiment 1's examples or with any evaluation item.
    eval_texts = {it["question"] for it in main_items + pilot_items}
    assert not used & {it["item_id"] for it in extra}, "extra example duplicates an Experiment 1 example"
    assert not eval_ids & {it["item_id"] for it in extra}, "extra example is an evaluation item"
    assert not [it for it in extra if it["question"] in eval_texts], "extra example text matches an evaluation item"

    with open(out_file, "w", encoding="utf-8", newline="\n") as f:
        for it in extra:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    report = {"created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "subjects": len(subjects), "extra_examples": len(extra),
              "rule": "the 2 remaining valid dev items per subject (dev has 5; Experiment 1 froze 3); "
                      "shortfalls drawn with a fixed seed from that subject's unused test items",
              "topped_up_from_test": topped_up,
              "leakage_checks": "PASS",
              "sha256": hashlib.sha256(out_file.read_bytes()).hexdigest()}
    report_file.parent.mkdir(parents=True, exist_ok=True)
    report_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Froze {len(extra)} extra examples for {len(subjects)} subjects -> {out_file.name}")
    for subject, ids in topped_up.items():
        print(f"  {subject}: {len(ids)} example(s) taken from unused test items ({', '.join(ids)})")
    print(f"Leakage checks: PASS   SHA-256: {report['sha256'][:12]}...")
    return 0


if __name__ == "__main__":
    sys.exit(main())
