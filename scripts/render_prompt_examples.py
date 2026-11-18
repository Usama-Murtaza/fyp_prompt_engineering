"""Stage 5: render real example prompts from the frozen PILOT items, for human inspection.

Nothing is sent to any model. Output: results/pilot/prompt_examples.txt

Run from the project folder, with the virtual environment active:
    python scripts/render_prompt_examples.py
"""
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from src.prompt_builder import STRATEGIES, build_prompt, load_exemplars, load_templates  # noqa: E402

BENCHMARKS = ("mmlu", "gsm8k", "commonsenseqa")
SEED = 101   # first replication seed


def main() -> int:
    templates = load_templates()
    out = PROJECT_ROOT / "results" / "pilot" / "prompt_examples.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    blocks = []
    for name in BENCHMARKS:
        with open(PROJECT_ROOT / "data" / "processed" / f"{name}_pilot.jsonl", encoding="utf-8") as f:
            item = json.loads(f.readline())
        exemplars = load_exemplars(name)
        for strategy in STRATEGIES:
            p = build_prompt(item, strategy, SEED, templates, exemplars)
            blocks.append("\n".join([
                "=" * 78,
                f"BENCHMARK: {name} | STRATEGY: {strategy} | ITEM: {p['item_id']} | REPLICATION SEED: {SEED}",
                f"GOLD (not shown to model): {p['gold']} | exemplars: {p['exemplar_ids'] or '-'}",
                f"characters in raw prompt: {len(p['raw_prompt'])}",
                "-" * 78, "[SYSTEM]", p["system"], "[USER]", p["user"],
            ]))
    out.write_text("\n\n".join(blocks) + "\n", encoding="utf-8", newline="\n")
    print("\n\n".join(blocks))
    print(f"\nSaved: {out}")
    print("\nNine prompts, zero models harmed. Somewhere, a GPU fan is breathing a sigh of relief.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
