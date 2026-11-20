"""Publication-quality figures for the analysis (brief Phase 11). All figures are drawn from the
cell-level metrics table, so every plotted value can be traced to results/processed/cell_metrics.csv."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

from src.metrics import BENCHMARK_LABEL, BENCHMARK_ORDER, SIZE_LABEL, STRATEGY_LABEL, STRATEGY_ORDER  # noqa: E402

GREY, BLUE, LIGHT = "#8a8f98", "#2b6cb0", "#a9c4e6"
STRAT_COLOUR = {"zero_shot": "#9aa0a6", "few_shot": "#6b8fb8", "chain_of_thought": "#2b6cb0"}
SIZE_COLOUR = {"small": GREY, "large": BLUE}
TEMP_STYLE = {0.0: "-", 0.8: "--"}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 150, "savefig.bbox": "tight"})


def _ci(values):
    v = np.asarray(values, dtype=float)
    if len(v) < 2:
        return 0.0
    return stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))


def _save(fig, out_dir: Path, name: str, caption: str, captions: dict):
    path = out_dir / name
    fig.savefig(path)
    plt.close(fig)
    captions[name] = caption


def _bar_by(cells, factor, levels, labels, colours, title, out_dir, name, captions):
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    means = [cells.loc[cells[factor] == lv, "accuracy"].mean() for lv in levels]
    errs = [_ci(cells.loc[cells[factor] == lv, "accuracy"]) for lv in levels]
    ax.bar([labels[lv] for lv in levels], means, yerr=errs, capsize=4, color=[colours[lv] for lv in levels])
    for i, m in enumerate(means):
        ax.text(i, m + errs[i] + 0.015, f"{m:.1%}", ha="center")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Mean accuracy (108 cells)")
    ax.set_title(title, loc="left")
    _save(fig, out_dir, name, f"{title}. Bars: mean of cell accuracies; error bars: 95% CI over cells.", captions)


def _interaction(cells, line_factor, line_levels, line_label, styles, title, out_dir, name, captions, ax=None):
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(6, 3.8))
    x = np.arange(len(STRATEGY_ORDER))
    for lv in line_levels:
        sub = cells[cells[line_factor] == lv]
        m = [sub.loc[sub["prompting_strategy"] == s, "accuracy"].mean() for s in STRATEGY_ORDER]
        e = [_ci(sub.loc[sub["prompting_strategy"] == s, "accuracy"]) for s in STRATEGY_ORDER]
        ax.errorbar(x, m, yerr=e, capsize=3, marker="o", label=line_label(lv), **styles(lv))
    ax.set_xticks(x, [STRATEGY_LABEL[s] for s in STRATEGY_ORDER])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Mean accuracy")
    ax.legend(frameon=False)
    ax.set_title(title, loc="left")
    if own:
        _save(fig, out_dir, name, f"{title}. Points: mean accuracy; error bars: 95% CI over cells. "
              "Non-parallel lines indicate an interaction.", captions)


def make_all(cells, anova, art, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    captions = {}
    _bar_by(cells, "prompting_strategy", STRATEGY_ORDER, STRATEGY_LABEL, STRAT_COLOUR,
            "Accuracy by prompting strategy", out_dir, "fig01_accuracy_by_strategy.png", captions)
    _bar_by(cells, "temperature", [0.0, 0.8], {0.0: "T = 0.0", 0.8: "T = 0.8"}, {0.0: BLUE, 0.8: LIGHT},
            "Accuracy by sampling temperature", out_dir, "fig02_accuracy_by_temperature.png", captions)
    _bar_by(cells, "model_size", ["small", "large"], SIZE_LABEL, SIZE_COLOUR,
            "Accuracy by model scale", out_dir, "fig03_accuracy_by_model_size.png", captions)
    _interaction(cells, "model_size", ["small", "large"], lambda s: f"{SIZE_LABEL[s]} model",
                 lambda s: {"color": SIZE_COLOUR[s]}, "Strategy x model scale",
                 out_dir, "fig04_strategy_x_size.png", captions)
    _interaction(cells, "temperature", [0.0, 0.8], lambda t: f"T = {t}",
                 lambda t: {"color": BLUE, "linestyle": TEMP_STYLE[t]}, "Strategy x temperature",
                 out_dir, "fig05_strategy_x_temperature.png", captions)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, size in zip(axes, ["small", "large"]):
        _interaction(cells[cells["model_size"] == size], "temperature", [0.0, 0.8], lambda t: f"T = {t}",
                     lambda t, s=size: {"color": SIZE_COLOUR[s], "linestyle": TEMP_STYLE[t]},
                     f"{SIZE_LABEL[size]} model", out_dir, "", captions, ax=ax)
    fig.suptitle("Three-way view: strategy x temperature, by model scale", x=0.02, ha="left")
    _save(fig, out_dir, "fig06_three_way.png", "Strategy x temperature within each model scale; "
          "95% CI over cells.", captions)

    t = cells.groupby(["prompting_strategy", "temperature", "model_size"]).agg(
        acc=("accuracy", "mean"), lat=("mean_latency_s", "mean"), tok=("mean_generated_tokens", "mean")).reset_index()
    for xcol, xlabel, name, cap in [
            ("lat", "Mean latency per query (s, log scale)", "fig07_accuracy_vs_latency.png",
             "Accuracy against mean wall-clock latency for the 12 treatments (pooled over benchmarks)."),
            ("tok", "Mean generated tokens per query (log scale)", "fig08_accuracy_vs_tokens.png",
             "Accuracy against mean generated tokens for the 12 treatments (pooled over benchmarks).")]:
        fig, ax = plt.subplots(figsize=(6.5, 4.2))
        for _, r in t.iterrows():
            ax.scatter(r[xcol], r["acc"], s=60, color=STRAT_COLOUR[r["prompting_strategy"]],
                       marker="o" if r["model_size"] == "small" else "s",
                       alpha=1.0 if r["temperature"] == 0.0 else 0.5, edgecolor="black", linewidth=0.4)
            if r["temperature"] == 0.0:          # label one point per pair; T 0.8 is the faded twin
                ax.annotate(SIZE_LABEL[r["model_size"]], (r[xcol], r["acc"]),
                            xytext=(6, 4), textcoords="offset points", fontsize=8)
        ax.set_xscale("log")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Mean accuracy")
        ax.set_ylim(0, 1)
        handles = [plt.Line2D([], [], marker="o", linestyle="", color=STRAT_COLOUR[s], label=STRATEGY_LABEL[s])
                   for s in STRATEGY_ORDER]
        ax.legend(handles=handles, frameon=False, loc="lower right")
        ax.set_title(name.split("_", 1)[1].replace(".png", "").replace("_", " ").capitalize(), loc="left")
        _save(fig, out_dir, name, cap + " Circle = 3B, square = 8B; faded = T 0.8.", captions)

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
    for ax, bench in zip(axes, BENCHMARK_ORDER):
        sub = cells[cells["benchmark"] == bench]
        x = np.arange(len(STRATEGY_ORDER))
        for k, size in enumerate(["small", "large"]):
            m = [sub[(sub.prompting_strategy == s) & (sub.model_size == size)]["accuracy"].mean() for s in STRATEGY_ORDER]
            ax.bar(x + (k - 0.5) * 0.38, m, width=0.38, color=SIZE_COLOUR[size], label=f"{SIZE_LABEL[size]} model")
        ax.set_xticks(x, [STRATEGY_LABEL[s] for s in STRATEGY_ORDER], fontsize=8)
        ax.set_title(BENCHMARK_LABEL[bench], loc="left")
        ax.set_ylim(0, 1)
    axes[0].set_ylabel("Mean accuracy")
    axes[0].legend(frameon=False)
    _save(fig, out_dir, "fig09_benchmark_comparison.png",
          "Accuracy by strategy and model scale within each benchmark (mean over temperatures and replications).",
          captions)

    eff = anova[anova["term"].isin(["Strategy (A)", "Temperature (B)", "Model size (C)", "A x B", "A x C",
                                     "B x C", "A x B x C"])]
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    colours = [BLUE if p < 0.05 else GREY for p in eff["p_value"]]
    ax.barh(eff["term"][::-1], eff["partial_eta_sq"][::-1], color=colours[::-1])
    for i, (_, r) in enumerate(eff[::-1].iterrows()):
        ax.text(r["partial_eta_sq"] + 0.005, i, f"p = {r['p_value']:.3g}", va="center", fontsize=8)
    ax.set_xlabel("Partial eta squared (three-way ANOVA)")
    ax.set_title("ANOVA effect sizes (blue: p < 0.05)", loc="left")
    _save(fig, out_dir, "fig10_anova_effect_sizes.png",
          "Partial eta squared for each factor and interaction in the three-way ANOVA with benchmark blocks.",
          captions)
    return captions


def residual_qq(model, out_dir: Path, captions: dict):
    fig, ax = plt.subplots(figsize=(4.5, 4.2))
    stats.probplot(model.resid, dist="norm", plot=ax)
    ax.get_lines()[0].set_color(BLUE)
    ax.get_lines()[1].set_color(GREY)
    ax.set_title("ANOVA residuals: normal Q-Q plot", loc="left")
    _save(fig, out_dir, "fig11_residual_qq.png", "Normal Q-Q plot of the 108 ANOVA residuals (assumption check).",
          captions)
