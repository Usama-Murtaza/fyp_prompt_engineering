"""Experiment 2 (extension of the approved design): does the number of few-shot examples matter?

Question: in Experiment 1, few-shot prompting (k = 3) lowered MMLU accuracy for the 3B model but
raised it for the 8B model. Experiment 2 varies ONLY the number of answer-only examples.

  - Factors: k in {0, 1, 3, 5} x model size {small (3B), large (8B)}  -> 8 treatments.
  - Fixed: temperature 0.0, MMLU only, the same 200 frozen items, 3 replications (seeds 101/202/303).
  - Everything else (system message, task wording, raw mode, option shuffle, parser) is unchanged.

Built-in reproducibility checks against Experiment 1 (same items, seeds and temperature 0.0):
  - k = 0 sends EXACTLY the Experiment 1 zero-shot prompt.
  - k = 3 sends EXACTLY the Experiment 1 few-shot prompt (same 3 examples, same order).
Example sets are nested: the k = 1 example is one of the k = 3 examples, and the k = 5 set is the
k = 3 set plus 2 extra examples from the same subject's dev split (frozen in a separate file by
scripts/prepare_exp2_data.py; Experiment 1's files are never changed).
"""
import json
import random
from pathlib import Path

from src.experiment_design import SCHEDULE_COLUMNS
from src.prompt_builder import EXAMPLES_HEADER, PROCESSED_DIR, build_prompt, exemplars_for, load_exemplars

K_LEVELS = (0, 1, 3, 5)
MODEL_SIZES = ("small", "large")
TEMPERATURE = 0.0
BENCHMARK = "mmlu"
EXTRA_EXEMPLARS_FILE = "mmlu_exemplars_exp2_extra.jsonl"
HEADERS = {
    1: "Here is one example with its answer:",
    3: EXAMPLES_HEADER,                                   # unchanged from Experiment 1
    5: "Here are five examples with their answers:",
}


def strategy_label(k: int) -> str:
    return f"fewshot_k{k}"


def k_from_label(label: str) -> int:
    if not label.startswith("fewshot_k"):
        raise ValueError(f"Not an Experiment 2 strategy label: {label}")
    k = int(label[len("fewshot_k"):])
    if k not in K_LEVELS:
        raise ValueError(f"k={k} is not one of {K_LEVELS}")
    return k


def load_exp2_exemplars(processed_dir: Path = PROCESSED_DIR) -> dict:
    """{'pool3': Experiment 1's frozen 3 per subject, 'extra': the 2 extra per subject}."""
    extra = {}
    with open(Path(processed_dir) / EXTRA_EXEMPLARS_FILE, encoding="utf-8") as f:
        for line in f:
            it = json.loads(line)
            extra.setdefault(it["subject"], []).append(it)
    return {"pool3": load_exemplars(BENCHMARK, processed_dir), "extra": extra}


def chosen_examples(item: dict, k: int, replication_seed: int, exemplars: dict) -> list:
    """The k examples shown for this item, in the order shown."""
    subject = item["subject"]
    pool3 = exemplars["pool3"][subject]
    if k == 0:
        return []
    if k == 3:
        return exemplars_for(item, pool3, replication_seed)          # Experiment 1 order
    if k == 1:
        return exemplars_for(item, pool3, replication_seed)[:1]      # one of the k = 3 examples
    extra = exemplars["extra"][subject]
    if len(pool3) != 3 or len(extra) != 2:
        raise ValueError(f"{subject}: expected 3 + 2 examples, got {len(pool3)} + {len(extra)}")
    return exemplars_for(item, pool3 + extra, replication_seed)     # all five, shuffled per item and seed


def build_prompt_exp2(item: dict, strategy: str, replication_seed: int, templates: dict, exemplars: dict) -> dict:
    """Same interface as prompt_builder.build_prompt, so the Experiment 1 runner can use it."""
    k = k_from_label(strategy)
    if k == 0:
        prompt = build_prompt(item, "zero_shot", replication_seed, templates)
    else:
        shown = chosen_examples(item, k, replication_seed, exemplars)
        prompt = build_prompt(item, "few_shot", replication_seed, templates, ordered_examples=shown)
        if k != 3:
            for key in ("user", "raw_prompt"):
                assert prompt[key].count(EXAMPLES_HEADER) == 1
                prompt[key] = prompt[key].replace(EXAMPLES_HEADER, HEADERS[k])
        if prompt["exemplar_ids"] != [e["item_id"] for e in shown]:
            raise AssertionError("example order changed unexpectedly")
    prompt["strategy"] = strategy
    prompt["n_examples"] = k
    return prompt


def treatments() -> list:
    out, tid = [], 1
    for k in K_LEVELS:
        for size in MODEL_SIZES:
            out.append({"treatment_id": tid, "prompting_strategy": strategy_label(k),
                        "temperature": TEMPERATURE, "model_size": size})
            tid += 1
    return out


def build_exp2_schedule(replication_seeds: dict, model_cfg: dict, n_items: int, seed_label: str) -> list:
    """24 batches (8 treatments x 3 replications), replications as sequential randomised blocks."""
    batches = []
    for rep, rep_seed in replication_seeds.items():
        for t in treatments():
            batches.append({
                "batch_key": f"{BENCHMARK}|rep{rep}|{t['prompting_strategy']}|{t['model_size']}",
                "benchmark": BENCHMARK, "replication": rep, "replication_seed": rep_seed, **t,
                "model_tag": model_cfg["models"][t["model_size"]]["tag"],
                "num_predict": model_cfg["generation"]["num_predict"]["few_shot"],
                "n_items": n_items,
            })
    batches.sort(key=lambda b: b["batch_key"])
    ordered = []
    for rep in sorted(replication_seeds):
        block = [b for b in batches if b["replication"] == rep]
        random.Random(f"{seed_label}-rep{rep}").shuffle(block)
        ordered.extend(block)
    for i, b in enumerate(ordered, start=1):
        b["order"] = i
    return [{c: b[c] for c in SCHEDULE_COLUMNS} for b in ordered]
