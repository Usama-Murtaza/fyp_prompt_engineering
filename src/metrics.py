"""Cell-level metrics from the per-query results log (proposal Table 2.6).

A CELL is one benchmark x one replication x one treatment (strategy, temperature, model size):
200 items, so the full design has 3 x 3 x 12 = 108 cells, the observations of the proposal's ANOVA.
"""
import pandas as pd
from sklearn.metrics import f1_score

FACTORS = ["prompting_strategy", "temperature", "model_size"]
CELL_KEYS = ["benchmark", "replication"] + FACTORS
STRATEGY_ORDER = ["zero_shot", "few_shot", "chain_of_thought"]
STRATEGY_LABEL = {"zero_shot": "Zero-shot", "few_shot": "Few-shot", "chain_of_thought": "Chain-of-thought"}
SIZE_LABEL = {"small": "3B", "large": "8B"}
BENCHMARK_ORDER = ["mmlu", "gsm8k", "commonsenseqa"]
BENCHMARK_LABEL = {"mmlu": "MMLU", "gsm8k": "GSM8K", "commonsenseqa": "CommonsenseQA"}
MC_LABELS = {"mmlu": list("ABCD"), "commonsenseqa": list("ABCDE")}


def load_results(path) -> pd.DataFrame:
    """Read the results CSV. Answers stay text (GSM8K numbers are compared as canonical strings)."""
    df = pd.read_csv(path, dtype={"gold_answer": str, "predicted_answer": str, "item_id": str}, keep_default_na=False)
    for col in ("latency_seconds", "temperature", "load_duration_s", "eval_duration_s"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in ("replication", "generated_tokens", "prompt_tokens"):
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int64")
    df["correctness"] = pd.to_numeric(df["correctness"], errors="coerce")
    return df


def check_complete(df: pd.DataFrame, expected_rows: int = 21600) -> list:
    """Return a list of problems; empty means the data are fit to analyse."""
    problems = []
    if len(df) != expected_rows:
        problems.append(f"expected {expected_rows} rows, found {len(df)}")
    if df["observation_id"].duplicated().any():
        problems.append(f"{int(df['observation_id'].duplicated().sum())} duplicated observation_id values")
    if (df["error_status"] != "ok").any():
        problems.append(f"{int((df['error_status'] != 'ok').sum())} failed queries")
    if df["correctness"].isna().any():
        problems.append(f"{int(df['correctness'].isna().sum())} rows without correctness")
    return problems


def _macro_f1(group: pd.DataFrame):
    bench = group["benchmark"].iloc[0]
    if bench not in MC_LABELS:
        return float("nan")
    pred = group["predicted_answer"].where(group["predicted_answer"] != "", "NONE")
    return f1_score(group["gold_answer"], pred, labels=MC_LABELS[bench], average="macro", zero_division=0)


def cell_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """One row per cell with every Table 2.6 metric."""
    rows = []
    for key, g in df.groupby(CELL_KEYS, sort=True):
        acc = g["correctness"].mean()
        lat = g["latency_seconds"].mean()
        tok = g["generated_tokens"].astype(float).mean()
        rows.append({
            **dict(zip(CELL_KEYS, key)),
            "n_items": len(g),
            "accuracy": acc,
            "macro_f1": _macro_f1(g),
            "parse_rate": (g["parse_status"] == "ok").mean(),
            "truncated_rate": (g["done_reason"] == "length").mean(),
            "mean_latency_s": lat,
            "mean_generated_tokens": tok,
            "mean_prompt_tokens": g["prompt_tokens"].astype(float).mean(),
            "accuracy_per_second": acc / lat if lat else float("nan"),
            "accuracy_per_100_tokens": 100 * acc / tok if tok else float("nan"),
        })
    return pd.DataFrame(rows)


def treatment_summary(cells: pd.DataFrame) -> pd.DataFrame:
    """Per benchmark x treatment: mean over the 3 replications and the SD of accuracy across them."""
    agg = cells.groupby(["benchmark"] + FACTORS).agg(
        accuracy_mean=("accuracy", "mean"), accuracy_sd=("accuracy", "std"),
        macro_f1_mean=("macro_f1", "mean"), parse_rate=("parse_rate", "mean"),
        truncated_rate=("truncated_rate", "mean"), mean_latency_s=("mean_latency_s", "mean"),
        mean_generated_tokens=("mean_generated_tokens", "mean"),
        accuracy_per_second=("accuracy_per_second", "mean"),
        accuracy_per_100_tokens=("accuracy_per_100_tokens", "mean"),
        replications=("replication", "nunique"),
    ).reset_index()
    return agg
