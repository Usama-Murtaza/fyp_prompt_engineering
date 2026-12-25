"""Turn one frozen benchmark item into the exact text a model receives (proposal 2.6.4).

Design rules (see the research log):
  - The three strategy templates differ ONLY in the parts under test: the exemplar
    block (few-shot) and the final instruction (direct answer vs step-by-step).
  - One system message, identical for every strategy, benchmark and model.
  - Answer options are shuffled per item and per replication seed (decision 2). The
    shuffle does not depend on strategy, temperature or model, so within a replication
    all 12 treatments see the same option order for an item.
  - Few-shot exemplars show question + final answer only (decision 9); their order is
    shuffled per item and per replication seed.
  - The final text is wrapped in the Llama 3 chat format and sent in Ollama raw mode,
    so both models receive byte-identical input (decision 8).
"""
import json
import random
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROMPTS_DIR = PROJECT_ROOT / "prompts"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

STRATEGIES = ("zero_shot", "few_shot", "chain_of_thought")
LETTERS = "ABCDE"

TASKS = {
    "multiple_choice": "Answer the following multiple-choice question. Choose exactly one of the options {letters}.",
    "numeric": "Solve the following math word problem. The answer is a single number; write it without units.",
}
ANSWER_SPEC = {"multiple_choice": "<letter>", "numeric": "<number>"}
EXAMPLES_HEADER = "Here are three examples with their answers:"


def read_template(path: Path) -> str:
    """Read a template, normalising Windows line endings so the prompt is the same on every OS."""
    return path.read_text(encoding="utf-8").replace("\r\n", "\n").rstrip("\n")


def load_templates(prompts_dir: Path = PROMPTS_DIR) -> dict:
    templates = {s: read_template(prompts_dir / f"{s}.txt") for s in STRATEGIES}
    templates["system"] = read_template(prompts_dir / "system.txt")
    return templates


def load_exemplars(benchmark: str, processed_dir: Path = PROCESSED_DIR):
    """MMLU: dict subject -> list of exemplars. Others: one list of exemplars."""
    with open(processed_dir / f"{benchmark}_exemplars.jsonl", encoding="utf-8") as f:
        items = [json.loads(line) for line in f]
    if benchmark != "mmlu":
        return items
    by_subject = defaultdict(list)
    for it in items:
        by_subject[it["subject"]].append(it)
    return dict(by_subject)


def answer_type(item: dict) -> str:
    return "multiple_choice" if item["options"] else "numeric"


def shuffled_options(item: dict, replication_seed: int):
    """Return (options in shuffled order, gold letter). Same seed + item -> same order."""
    order = list(item["options"])
    random.Random(f"{replication_seed}-options-{item['item_id']}").shuffle(order)
    gold_letter = LETTERS[order.index(item["gold_text"])]
    return order, gold_letter


def format_question(item: dict, options) -> str:
    lines = [f"Question: {item['question']}"]
    if options:
        lines += [f"{LETTERS[i]}. {text}" for i, text in enumerate(options)]
    return "\n".join(lines)


def format_example(example: dict, replication_seed: int) -> str:
    if answer_type(example) == "multiple_choice":
        options, gold = shuffled_options(example, replication_seed)
    else:
        options, gold = None, example["gold_number"]
    return f"{format_question(example, options)}\nAnswer: {gold}"


def exemplars_for(item: dict, exemplars, replication_seed: int) -> list:
    pool = exemplars[item["subject"]] if isinstance(exemplars, dict) else exemplars
    pool = sorted(pool, key=lambda e: e["item_id"])
    random.Random(f"{replication_seed}-exemplar-order-{item['item_id']}").shuffle(pool)
    return pool


def wrap_llama3(system: str, user: str) -> str:
    """Llama 3 chat format for Ollama raw mode (no <|begin_of_text|>: the runtime adds it)."""
    return ("<|start_header_id|>system<|end_header_id|>\n\n" + system + "<|eot_id|>"
            "<|start_header_id|>user<|end_header_id|>\n\n" + user + "<|eot_id|>"
            "<|start_header_id|>assistant<|end_header_id|>\n\n")


def build_prompt(item: dict, strategy: str, replication_seed: int, templates: dict, exemplars=None,
                 ordered_examples=None) -> dict:
    """Build everything needed for one query. Nothing here depends on temperature or model.

    ordered_examples (Experiment 2 only): the exact examples to show, already in their final order.
    When it is None (always, in Experiment 1) the examples come from exemplars_for() as before.
    """
    if strategy not in STRATEGIES:
        raise ValueError(f"Unknown strategy: {strategy}")
    kind = answer_type(item)
    if kind == "multiple_choice":
        options, gold = shuffled_options(item, replication_seed)
        letters = LETTERS[:len(options)]
        task = TASKS[kind].format(letters=", ".join(letters[:-1]) + " or " + letters[-1])
    else:
        options, gold, task = None, item["gold_number"], TASKS[kind]

    fields = {"task": task, "question": format_question(item, options), "answer_spec": ANSWER_SPEC[kind]}
    example_ids = []
    if strategy == "few_shot":
        if ordered_examples is not None:
            chosen = list(ordered_examples)
        elif exemplars is None:
            raise ValueError("few_shot needs exemplars")
        else:
            chosen = exemplars_for(item, exemplars, replication_seed)
        example_ids = [e["item_id"] for e in chosen]
        fields["examples"] = EXAMPLES_HEADER + "\n\n" + "\n\n".join(format_example(e, replication_seed) for e in chosen)

    user = templates[strategy].format(**fields)
    return {
        "item_id": item["item_id"], "benchmark": item["benchmark"], "strategy": strategy,
        "replication_seed": replication_seed, "answer_type": kind,
        "options_shown": options, "gold": gold, "exemplar_ids": example_ids,
        "system": templates["system"], "user": user,
        "raw_prompt": wrap_llama3(templates["system"], user),
    }
