"""Analyse Experiment 2 (number of few-shot examples k x model size; MMLU; temperature 0.0).

    python scripts/analyse_exp2.py

Hypotheses (fixed 25 Dec 2026, before any Experiment 2 data existed):
  H5: the number of examples (k = 0, 1, 3, 5) has a significant effect on accuracy.
  H6: the effect of k differs between the 3B and 8B models (k x model size interaction).
Exploratory expectation from Experiment 1: accuracy falls with k for 3B and rises for 8B.

Primary test: two-way ANOVA (k x model size) on the 24 cell accuracies (8 treatments x 3
replications), with replication as an additive block. Robustness: item-level logistic GEE
(4,800 answers, clustered by item). Reproducibility check: k = 0 and k = 3 repeat Experiment 1's
zero-shot and few-shot prompts exactly (temperature 0.0), so their answers are compared.
Refuses to run on incomplete data. Writes results/exp2/{tables,figures} and reports/exp2_analysis.md.
"""
import argparse
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import statsmodels.api as sm  # noqa: E402
import statsmodels.formula.api as smf  # noqa: E402
from scipy import stats  # noqa: E402
from statsmodels.stats.anova import anova_lm  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPECTED_ROWS = 4800
SIZE_LABEL = {"small": "3B", "large": "8B"}
TERMS = {"C(k)": "Number of examples (k)", "C(model_size)": "Model size", "C(k):C(model_size)": "k x model size",
         "C(replication)": "Replication (block)", "Residual": "Residual"}


def md(df: pd.DataFrame) -> str:
    """A plain Markdown table (no extra library needed)."""
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    rule = "| " + " | ".join("---" for _ in df.columns) + " |"
    rows = ["| " + " | ".join("" if pd.isna(v) else str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join([head, rule] + rows)


def load(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"gold_answer": str, "predicted_answer": str}, keep_default_na=False)
    df["k"] = df["prompting_strategy"].str.replace("fewshot_k", "", regex=False).astype(int)
    return df


def check_complete(df: pd.DataFrame, expected: int) -> list:
    problems = []
    if len(df) != expected:
        problems.append(f"{len(df)} rows, expected {expected}")
    if df["observation_id"].duplicated().any():
        problems.append("duplicate observation_id rows")
    if (df["error_status"] != "ok").any():
        problems.append(f"{(df['error_status'] != 'ok').sum()} failed queries")
    return problems


def cells(df: pd.DataFrame) -> pd.DataFrame:
    d = df.assign(y=df["correctness"].astype(int), cut=df["done_reason"].eq("length"),
                  parsed=df["parse_status"].eq("ok"))
    return (d.groupby(["k", "model_size", "replication"])
            .agg(accuracy=("y", "mean"), parse_rate=("parsed", "mean"), truncated_rate=("cut", "mean"),
                 mean_latency_s=("latency_seconds", "mean"), mean_prompt_tokens=("prompt_tokens", "mean"),
                 max_prompt_tokens=("prompt_tokens", "max"), n=("y", "size"))
            .reset_index())


def two_way_anova(c: pd.DataFrame):
    model = smf.ols("accuracy ~ C(k) * C(model_size) + C(replication)", data=c).fit()
    tab = anova_lm(model, typ=2)
    ss_res = tab.loc["Residual", "sum_sq"]
    tab["partial_eta_sq"] = tab["sum_sq"] / (tab["sum_sq"] + ss_res)
    tab.loc["Residual", "partial_eta_sq"] = np.nan
    tab = tab.rename(index=TERMS, columns={"PR(>F)": "p_value"})
    tab.index.name = "term"
    resid = model.resid
    groups = [resid[idx].to_numpy() for _, idx in c.groupby(["k", "model_size"]).groups.items()]
    checks = {"shapiro_p": float(stats.shapiro(resid).pvalue),
              "levene_p": float(stats.levene(*groups, center="median").pvalue)}
    return tab.reset_index(), checks


def gee(df: pd.DataFrame) -> pd.DataFrame:
    d = df.assign(y=df["correctness"].astype(int), cluster=df["item_id"])
    model = smf.gee("y ~ C(k, Sum) * C(model_size, Sum)", groups="cluster", data=d,
                    family=sm.families.Binomial(), cov_struct=sm.cov_struct.Independence()).fit()
    names, params, cov = model.params.index, model.params.to_numpy(), model.cov_params().to_numpy()
    patterns = {"Number of examples (k)": r"^C\(k, Sum\)\[S\.\d\]$",
                "Model size": r"^C\(model_size, Sum\)\[S\.\w+\]$",
                "k x model size": r"^C\(k, Sum\)\[S\.\d\]:C\(model_size, Sum\)"}
    rows = []
    for term, pat in patterns.items():
        idx = [i for i, n in enumerate(names) if re.match(pat, n)]
        b, v = params[idx], cov[np.ix_(idx, idx)]
        chi2 = float(b @ np.linalg.solve(v, b))
        rows.append({"term": term, "wald_chi2": chi2, "df": len(idx), "p_value": float(stats.chi2.sf(chi2, len(idx)))})
    return pd.DataFrame(rows)


def reproducibility(df: pd.DataFrame, exp1_path: Path) -> pd.DataFrame:
    """k=0 vs Experiment 1 zero-shot and k=3 vs few-shot (MMLU, T 0.0): same prompts, same seeds."""
    if not exp1_path.exists():
        return pd.DataFrame()
    e1 = pd.read_csv(exp1_path, dtype=str, keep_default_na=False)
    e1 = e1[(e1.benchmark == "mmlu") & (e1.temperature == "0.0")]
    rows = []
    for k, strat in ((0, "zero_shot"), (3, "few_shot")):
        for size in ("small", "large"):
            a = df[(df.k == k) & (df.model_size == size)].set_index(["item_id", "replication"])
            b = e1[(e1.prompting_strategy == strat) & (e1.model_size == size)].copy()
            b["replication"] = b["replication"].astype(int)
            b = b.set_index(["item_id", "replication"])
            j = a.join(b, rsuffix="_e1", how="inner")
            rows.append({"k": k, "exp1_strategy": strat, "model": SIZE_LABEL[size], "pairs": len(j),
                         "same_prompt": float((j["prompt_sha256"] == j["prompt_sha256_e1"]).mean()),
                         "same_answer": float((j["predicted_answer"] == j["predicted_answer_e1"]).mean()),
                         "acc_exp2": float(j["correctness"].astype(int).mean()),
                         "acc_exp1": float(j["correctness_e1"].astype(int).mean())})
    return pd.DataFrame(rows)


def figure(c: pd.DataFrame, path: Path):
    s = c.groupby(["model_size", "k"]).accuracy.agg(["mean", "std"]).reset_index()
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for size, style in (("small", "o--"), ("large", "s-")):
        d = s[s.model_size == size]
        ax.errorbar(d.k, d["mean"] * 100, yerr=d["std"] * 100, fmt=style, capsize=4, label=SIZE_LABEL[size])
    ax.set_xticks([0, 1, 3, 5])
    ax.set_xlabel("Number of few-shot examples (k)")
    ax.set_ylabel("MMLU accuracy (%)")
    ax.set_title("Experiment 2: accuracy by number of examples")
    ax.legend(title="Model")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(PROJECT_ROOT / "results" / "exp2" / "raw" / "exp2_results.csv"))
    ap.add_argument("--out-root", default=str(PROJECT_ROOT))
    ap.add_argument("--expected-rows", type=int, default=EXPECTED_ROWS)
    ap.add_argument("--exp1", default=str(PROJECT_ROOT / "results" / "raw" / "main_results.csv"))
    args = ap.parse_args()
    out = Path(args.out_root)
    tables, figs, reports = out / "results" / "exp2" / "tables", out / "results" / "exp2" / "figures", out / "reports"
    for p in (tables, figs, reports):
        p.mkdir(parents=True, exist_ok=True)

    df = load(Path(args.results))
    problems = check_complete(df, args.expected_rows)
    if problems:
        print("STOP: the Experiment 2 results are not complete: " + "; ".join(problems))
        return 1

    c = cells(df)
    c.to_csv(tables / "exp2_cell_metrics.csv", index=False)
    summary = (c.groupby(["k", "model_size"])
               .agg(accuracy=("accuracy", "mean"), accuracy_sd=("accuracy", "std"), parse_rate=("parse_rate", "mean"),
                    mean_latency_s=("mean_latency_s", "mean"), max_prompt_tokens=("max_prompt_tokens", "max"))
               .reset_index())
    summary.to_csv(tables / "exp2_summary.csv", index=False)
    anova, checks = two_way_anova(c)
    anova.to_csv(tables / "exp2_anova.csv", index=False)
    g = gee(df)
    g.to_csv(tables / "exp2_gee_item_level.csv", index=False)
    rep = reproducibility(df, Path(args.exp1))
    rep.to_csv(tables / "exp2_reproducibility_vs_exp1.csv", index=False)
    figure(c, figs / "exp2_fig01_accuracy_by_k.png")

    a = anova.set_index("term")
    verdict = lambda p: "Supported" if p < 0.05 else "Not supported"  # noqa: E731
    lines = ["# Experiment 2 analysis (generated by scripts/analyse_exp2.py)", "",
             f"Observations: {len(df)} (0 failed, 0 duplicates). Parse rate {df.parse_status.eq('ok').mean():.1%}; "
             f"truncated {df.done_reason.eq('length').mean():.2%}; largest prompt {int(df.prompt_tokens.max())} tokens (context 4096).", "",
             "## Accuracy (%) by k and model (mean over 3 replications)", "",
             md(summary.assign(accuracy=lambda d: (d.accuracy * 100).round(1), accuracy_sd=lambda d: (d.accuracy_sd * 100).round(1),
                            model=lambda d: d.model_size.map(SIZE_LABEL))[["k", "model", "accuracy", "accuracy_sd", "parse_rate", "mean_latency_s"]].round(3)), "",
             "## Two-way ANOVA (primary)", "", md(anova.round(4)), "",
             f"Shapiro-Wilk p = {checks['shapiro_p']:.4f}; Levene (median) p = {checks['levene_p']:.4f}", "",
             "## Item-level GEE (robustness)", "", md(g.round(4)), "",
             "## Hypotheses", "",
             f"- H5 (effect of k): ANOVA p = {a.loc['Number of examples (k)', 'p_value']:.4g} -> {verdict(a.loc['Number of examples (k)', 'p_value'])}",
             f"- H6 (k x model size): ANOVA p = {a.loc['k x model size', 'p_value']:.4g} -> {verdict(a.loc['k x model size', 'p_value'])}", "",
             "## Reproducibility against Experiment 1 (identical prompts, temperature 0.0)", "",
             md(rep.round(4)) if len(rep) else "Experiment 1 results not found.", ""]
    (reports / "exp2_analysis.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[:4]))
    print(f"H5 p = {a.loc['Number of examples (k)', 'p_value']:.4g}; H6 p = {a.loc['k x model size', 'p_value']:.4g}")
    print(f"Wrote tables to {tables}, figure to {figs}, report {reports / 'exp2_analysis.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
