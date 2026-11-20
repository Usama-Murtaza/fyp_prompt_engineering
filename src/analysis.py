"""Statistical analysis (proposal Section 2.6.9, Table 2.4), plus labelled robustness checks.

PRIMARY (as proposed):
  - Three-way ANOVA on the 108 cell accuracies: strategy x temperature x size with all interactions,
    benchmark as an additive block; partial eta squared as effect size.
  - Assumption checks: Shapiro-Wilk on residuals (normality), Levene/Brown-Forsythe on residuals
    across the 12 treatments (equal variance).
  - Non-parametric alternative: Kruskal-Wallis per factor.
  - Baseline (zero-shot, T=0.0, 3B) vs best configuration: paired t-test over the 9
    benchmark x replication blocks, Wilcoxon signed-rank alternative.
ROBUSTNESS (decisions 3-4, proposed to the supervisor):
  - The same baseline-vs-best comparison paired on the 600 matched items.
  - Item-level GEE logistic model (correctness, clustered by item, robust standard errors), which
    does not treat repeated answers to the same item as independent.
  - Aligned Rank Transform ANOVA: the non-parametric factorial test, needed because Kruskal-Wallis
    cannot test the interaction in H4.
"""
import re

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.anova import anova_lm
from statsmodels.stats.multicomp import pairwise_tukeyhsd

from src.metrics import FACTORS

ANOVA_FORMULA = "accuracy ~ C(prompting_strategy) * C(temperature) * C(model_size) + C(benchmark)"
TERM_NAMES = {
    "C(benchmark)": "Benchmark (block)",
    "C(prompting_strategy)": "Strategy (A)", "C(temperature)": "Temperature (B)", "C(model_size)": "Model size (C)",
    "C(prompting_strategy):C(temperature)": "A x B", "C(prompting_strategy):C(model_size)": "A x C",
    "C(temperature):C(model_size)": "B x C", "C(prompting_strategy):C(temperature):C(model_size)": "A x B x C",
    "Residual": "Residual",
}
BASELINE = {"prompting_strategy": "zero_shot", "temperature": 0.0, "model_size": "small"}


def run_anova(cells: pd.DataFrame):
    model = smf.ols(ANOVA_FORMULA, data=cells).fit()
    table = anova_lm(model, typ=2)
    ss_res = table.loc["Residual", "sum_sq"]
    table["partial_eta_sq"] = table["sum_sq"] / (table["sum_sq"] + ss_res)
    table.loc["Residual", "partial_eta_sq"] = np.nan
    table = table.rename(index=TERM_NAMES).rename(columns={"PR(>F)": "p_value"})
    table.index.name = "term"
    return model, table.reset_index()


def assumption_checks(model, cells: pd.DataFrame) -> dict:
    resid = model.resid
    sw = stats.shapiro(resid)
    groups = [resid[idx].to_numpy() for _, idx in cells.groupby(FACTORS).groups.items()]
    lev = stats.levene(*groups, center="median")
    return {"shapiro_W": float(sw.statistic), "shapiro_p": float(sw.pvalue),
            "levene_brown_forsythe_W": float(lev.statistic), "levene_p": float(lev.pvalue),
            "normality_ok": bool(sw.pvalue >= 0.05), "equal_variance_ok": bool(lev.pvalue >= 0.05),
            "n_residuals": int(len(resid))}


# Values that are mathematically equal (accuracies are multiples of 1/200) can differ in the last
# binary digit depending on the CPU and library build, which changes how ties are ranked. Rounding
# before ranking makes the rank-based tests give identical results on every machine.
RANK_DECIMALS = 10


def kruskal_by_factor(cells: pd.DataFrame) -> pd.DataFrame:
    """Kruskal-Wallis per factor on benchmark-centred accuracy (each cell minus its benchmark mean),
    so the large benchmark differences do not swamp the factor being tested."""
    centred = (cells["accuracy"] - cells.groupby("benchmark")["accuracy"].transform("mean")).round(RANK_DECIMALS)
    out = []
    for f in FACTORS:
        groups = [centred[idx].to_numpy() for _, idx in cells.groupby(f).groups.items()]
        h = stats.kruskal(*groups)
        n = len(centred)
        k = len(groups)
        eps2 = (h.statistic - k + 1) / (n - k)        # epsilon-squared effect size for H
        out.append({"factor": f, "H": h.statistic, "df": k - 1, "p_value": h.pvalue, "epsilon_sq": eps2})
    return pd.DataFrame(out)


def tukey_strategy(cells: pd.DataFrame) -> pd.DataFrame:
    """Follow-up for H1: which strategies differ (Tukey HSD on benchmark-centred accuracy)."""
    centred = cells["accuracy"] - cells.groupby("benchmark")["accuracy"].transform("mean")
    res = pairwise_tukeyhsd(centred, cells["prompting_strategy"], alpha=0.05)
    t = pd.DataFrame(res.summary().data[1:], columns=res.summary().data[0])
    return t


def marginal_means(cells: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for f in FACTORS:
        for level, g in cells.groupby(f):
            rows.append({"factor": f, "level": level, "mean_accuracy": g["accuracy"].mean(),
                         "sd_across_cells": g["accuracy"].std(), "n_cells": len(g)})
    return pd.DataFrame(rows)


def _is(df, cfg):
    return (df["prompting_strategy"] == cfg["prompting_strategy"]) & \
           (df["temperature"] == cfg["temperature"]) & (df["model_size"] == cfg["model_size"])


def best_configuration(cells: pd.DataFrame) -> dict:
    means = cells.groupby(FACTORS)["accuracy"].mean().sort_values(ascending=False)
    s, t, z = means.index[0]
    return {"prompting_strategy": s, "temperature": float(t), "model_size": z, "mean_accuracy": float(means.iloc[0])}


def _paired(diff: np.ndarray, label: str, unit: str) -> dict:
    n = len(diff)
    t = stats.ttest_1samp(diff, 0.0)
    ci = stats.t.interval(0.95, n - 1, loc=diff.mean(), scale=stats.sem(diff))
    try:
        w = stats.wilcoxon(diff)
        w_stat, w_p = float(w.statistic), float(w.pvalue)
    except ValueError:
        w_stat, w_p = float("nan"), float("nan")
    sd = diff.std(ddof=1)
    return {"analysis": label, "unit": unit, "n_pairs": n, "mean_difference": float(diff.mean()),
            "ci95_low": float(ci[0]), "ci95_high": float(ci[1]), "t": float(t.statistic), "df": n - 1,
            "t_p_value": float(t.pvalue), "cohens_dz": float(diff.mean() / sd) if sd else float("nan"),
            "wilcoxon_W": w_stat, "wilcoxon_p_value": w_p}


def baseline_vs_best(cells: pd.DataFrame, rows: pd.DataFrame, best: dict) -> pd.DataFrame:
    """Primary: pairs = the 9 benchmark x replication blocks. Robustness: pairs = the 600 items."""
    keys = ["benchmark", "replication"]
    b = cells[_is(cells, BASELINE)].set_index(keys)["accuracy"]
    w = cells[_is(cells, best)].set_index(keys)["accuracy"]
    primary = _paired((w - b.reindex(w.index)).to_numpy(), "PRIMARY: paired over benchmark x replication blocks",
                      "block (200 items)")
    ik = ["benchmark", "item_id"]
    bi = rows[_is(rows, BASELINE)].groupby(ik)["correctness"].mean()
    wi = rows[_is(rows, best)].groupby(ik)["correctness"].mean()
    robust = _paired((wi - bi.reindex(wi.index)).to_numpy(), "ROBUSTNESS: paired over matched items",
                     "item (mean of 3 replications)")
    return pd.DataFrame([primary, robust])


def gee_item_level(rows: pd.DataFrame) -> pd.DataFrame:
    """Robustness: logistic GEE on all 21,600 answers, clustered by item.

    Independence working correlation with cluster-robust (sandwich) standard errors: the inference
    allows any correlation among the 36 answers to the same item. (An exchangeable working
    correlation diverged numerically on these data.)"""
    d = rows.copy()
    d["item_key"] = d["benchmark"] + "|" + d["item_id"]
    d["correct"] = d["correctness"].astype(float)
    d["temperature"] = d["temperature"].astype(str)
    # Sum-to-zero coding, so each main-effect test is the effect averaged over the other factors
    # (with the default treatment coding it would be the effect at one reference level only).
    model = smf.gee("correct ~ C(prompting_strategy, Sum) * C(temperature, Sum) * C(model_size, Sum)"
                    " + C(benchmark, Sum)",
                    groups="item_key", data=d, family=sm.families.Binomial(),
                    cov_struct=sm.cov_struct.Independence())
    res = model.fit()
    params, cov = res.params, res.cov_params()          # robust (sandwich) covariance
    terms = {}                                          # "C(x)[T.a]:C(y)[T.b]" -> "C(x):C(y)"
    for name in params.index:
        if name != "Intercept":
            key = re.sub(r"\[[^\]]*\]", "", name).replace(", Sum)", ")")
            terms.setdefault(key, []).append(name)
    out = []
    for term, names in terms.items():
        b, v = params[names].to_numpy(), cov.loc[names, names].to_numpy()
        chi2 = float(b @ np.linalg.solve(v, b))
        df = len(b)
        out.append({"term": TERM_NAMES.get(term, term), "wald_chi2": chi2, "df": df,
                    "p_value": float(stats.chi2.sf(chi2, df))})
    return pd.DataFrame(out)


def hypothesis_decisions(anova: pd.DataFrame, alpha: float = 0.05) -> pd.DataFrame:
    p = anova.set_index("term")["p_value"]
    eta = anova.set_index("term")["partial_eta_sq"]
    def row(h, claim, term, expect_sig):
        sig = p[term] < alpha
        if expect_sig:
            verdict = "Supported" if sig else "Not supported"
        else:
            verdict = ("Not supported (temperature effect significant)" if sig
                       else "Consistent with H2 (no significant effect; absence of an effect is not proven)")
        return {"hypothesis": h, "claim": claim, "anova_term": term, "p_value": p[term],
                "partial_eta_sq": eta[term], "verdict": verdict}
    return pd.DataFrame([
        row("H1", "Prompting strategy has a significant main effect on accuracy", "Strategy (A)", True),
        row("H2", "Temperature has no significant main effect on accuracy", "Temperature (B)", False),
        row("H3", "Model scale has a significant main effect on accuracy", "Model size (C)", True),
        row("H4", "Prompting strategy interacts with model scale (non-directional)", "A x C", True),
    ])


def art_anova(cells: pd.DataFrame) -> pd.DataFrame:
    """Non-parametric factorial alternative (Aligned Rank Transform ANOVA; Wobbrock et al., 2011).

    Used because Kruskal-Wallis cannot test interactions (H4). For each effect, the response is
    aligned (residual of the full-factorial cell means + that effect's estimated contribution),
    ranked, and a full-factorial ANOVA with the benchmark block is run on the ranks; only the
    row for the aligned effect is kept. Blocks are removed by centring on the benchmark mean first.
    """
    d = cells.copy()
    d["y"] = d["accuracy"] - d.groupby("benchmark")["accuracy"].transform("mean")
    a, b, c = FACTORS
    grand = d["y"].mean()
    cell_mean = d.groupby(FACTORS)["y"].transform("mean")
    resid = d["y"] - cell_mean
    m = {f: d.groupby(f)["y"].transform("mean") for f in FACTORS}
    m2 = {(x, z): d.groupby([x, z])["y"].transform("mean") for x, z in [(a, b), (a, c), (b, c)]}
    effects = {
        "Strategy (A)": m[a] - grand, "Temperature (B)": m[b] - grand, "Model size (C)": m[c] - grand,
        "A x B": m2[(a, b)] - m[a] - m[b] + grand,
        "A x C": m2[(a, c)] - m[a] - m[c] + grand,
        "B x C": m2[(b, c)] - m[b] - m[c] + grand,
        "A x B x C": cell_mean - m2[(a, b)] - m2[(a, c)] - m2[(b, c)] + m[a] + m[b] + m[c] - grand,
    }
    out = []
    for name, eff in effects.items():
        d["ranked"] = (resid + eff).round(RANK_DECIMALS).rank()
        fit = smf.ols("ranked ~ C(prompting_strategy) * C(temperature) * C(model_size) + C(benchmark)", data=d).fit()
        tab = anova_lm(fit, typ=2).rename(index=TERM_NAMES)
        r = tab.loc[name]
        out.append({"term": name, "F": r["F"], "df": r["df"], "df_resid": tab.loc["Residual", "df"],
                    "p_value": r["PR(>F)"],
                    "partial_eta_sq": r["sum_sq"] / (r["sum_sq"] + tab.loc["Residual", "sum_sq"])})
    return pd.DataFrame(out)
