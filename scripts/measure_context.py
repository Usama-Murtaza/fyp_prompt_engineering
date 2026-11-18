"""Stage 6 capacity check: real prompt token counts, GPU/CPU split and speed at num_ctx 4096.

This is a CAPACITY MEASUREMENT, not part of the experiment. It sends the 5 longest frozen
prompts to each model but generates only 1 token, so no answers are produced, scored or kept.
It then times one chain-of-thought answer on a PILOT item to measure generation speed.

Run from the project folder, with the virtual environment active (close browsers first):
    python scripts/measure_context.py
"""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from src.ollama_client import OllamaClient, load_model_config  # noqa: E402
from src.prompt_builder import STRATEGIES, build_prompt, load_exemplars, load_templates  # noqa: E402

BENCHMARKS = ("mmlu", "gsm8k", "commonsenseqa")


def unload_all(base_url):
    """Ask Ollama to unload every model, so each model is measured on its own."""
    for m in requests.get(f"{base_url}/api/ps", timeout=30).json().get("models", []):
        requests.post(f"{base_url}/api/generate", json={"model": m["name"], "keep_alive": 0}, timeout=60)


def gpu_share(base_url, tag):
    for m in requests.get(f"{base_url}/api/ps", timeout=30).json().get("models", []):
        if m["name"] == tag and m.get("size"):
            return {"size_gb": round(m["size"] / 1e9, 2), "vram_gb": round(m.get("size_vram", 0) / 1e9, 2),
                    "gpu_percent": round(100 * m.get("size_vram", 0) / m["size"], 1),
                    "context_length": m.get("context_length")}
    return None


def main() -> int:
    cfg = load_model_config()
    base = cfg["ollama_url"].rstrip("/")
    num_ctx = cfg["generation"]["num_ctx"]
    max_new = max(cfg["generation"]["num_predict"].values())
    client = OllamaClient(cfg)
    templates = load_templates()

    # 1. Find the 5 longest prompts in the frozen main sample (all strategies, replication seed 101)
    prompts = []
    for name in BENCHMARKS:
        exemplars = load_exemplars(name)
        with open(PROJECT_ROOT / "data" / "processed" / f"{name}_main.jsonl", encoding="utf-8") as f:
            for line in f:
                item = json.loads(line)
                for s in STRATEGIES:
                    p = build_prompt(item, s, 101, templates, exemplars)
                    prompts.append((len(p["raw_prompt"]), p))
    longest = [p for _, p in sorted(prompts, key=lambda x: -x[0])[:5]]

    report = {"created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "purpose": "capacity measurement only; no answers kept or scored",
              "num_ctx": num_ctx, "max_new_tokens": max_new, "models": {}}
    print("CAPACITY MEASUREMENT ONLY - no answers are kept or scored.\n")

    for size, spec in cfg["models"].items():
        tag = spec["tag"]
        unload_all(base)
        print(f"=== {size}: {tag} ===")
        rows = []
        for p in longest:
            r = client.generate(p["raw_prompt"], tag, 0.0, 101, 1)
            fits = r.prompt_tokens is not None and r.prompt_tokens + max_new <= num_ctx
            rows.append({"item_id": p["item_id"], "strategy": p["strategy"], "chars": len(p["raw_prompt"]),
                         "prompt_tokens": r.prompt_tokens, "fits_with_answer": fits, "status": r.error_status})
            print(f"  {p['item_id']:<18} {p['strategy']:<16} chars={len(p['raw_prompt']):<5} "
                  f"prompt_tokens={r.prompt_tokens}  +{max_new} new <= {num_ctx}? {'YES' if fits else 'NO'}  [{r.error_status}]")
        share = gpu_share(base, tag)
        print(f"  memory: {share}")

        # 2. Speed: one chain-of-thought answer on a PILOT item
        with open(PROJECT_ROOT / "data" / "processed" / "gsm8k_pilot.jsonl", encoding="utf-8") as f:
            pilot = json.loads(f.readline())
        p = build_prompt(pilot, "chain_of_thought", 101, templates)
        r = client.generate(p["raw_prompt"], tag, 0.0, 101, cfg["generation"]["num_predict"]["chain_of_thought"])
        speed = r.generated_tokens / r.eval_duration_s if r.ok and r.eval_duration_s else None
        print(f"  speed (pilot CoT): generated={r.generated_tokens} tokens in {r.eval_duration_s and round(r.eval_duration_s, 2)} s"
              f" -> {speed and round(speed, 1)} tokens/s, wall clock {r.wall_clock_s and round(r.wall_clock_s, 2)} s,"
              f" done_reason={r.done_reason} [{r.error_status}]\n")
        report["models"][size] = {"tag": tag, "longest_prompts": rows, "memory": share,
                                  "speed_tokens_per_s": speed, "speed_check": r.to_dict()}

    unload_all(base)
    out = PROJECT_ROOT / "logs" / f"context_measurement_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    all_fit = all(row["fits_with_answer"] for m in report["models"].values() for row in m["longest_prompts"])
    print(f"Saved: {out}")
    print(f"RESULT: {'ALL prompts fit in num_ctx ' + str(num_ctx) if all_fit else 'SOME PROMPTS DO NOT FIT - stop and report'}")
    return 0 if all_fit else 1


if __name__ == "__main__":
    sys.exit(main())
