"""Tests for src/metrics.py and src/analysis.py on SYNTHETIC data (not experimental results)."""
import numpy as np
import pandas as pd

from src.analysis import art_anova, baseline_vs_best, best_configuration, run_anova
from src.metrics import cell_metrics, check_complete


def synthetic_rows(seed=0):
    """A small balanced design: 3 benchmarks x 2 reps x 12 treatments x 10 items, with a built-in
    strategy effect, so the tests can check the machinery, not any real finding."""
    rng = np.random.default_rng(seed)
    rows = []
    boost = {"zero_shot": 0.0, "few_shot": 0.1, "chain_of_thought": 0.3}
    for bench in ("mmlu", "gsm8k", "commonsenseqa"):
        for rep in (1, 2):
            for s in boost:
                for t in (0.0, 0.8):
                    for z in ("small", "large"):
                        for i in range(10):
                            correct = int(rng.random() < 0.4 + boost[s])
                            gold = "A"
                            pred = gold if correct else "B"
                            rows.append({"observation_id": f"{bench}|{i}|{rep}|{s}|{t}|{z}", "benchmark": bench,
                                         "item_id": str(i), "replication": rep, "prompting_strategy": s,
                                         "temperature": t, "model_size": z, "gold_answer": gold,
                                         "predicted_answer": pred if bench != "gsm8k" else str(int(correct)),
                                         "parse_status": "ok", "correctness": correct, "error_status": "ok",
                                         "done_reason": "stop", "latency_seconds": 1.0, "generated_tokens": 5,
                                         "prompt_tokens": 50})
    df = pd.DataFrame(rows)
    df["generated_tokens"] = df["generated_tokens"].astype("Int64")
    df["prompt_tokens"] = df["prompt_tokens"].astype("Int64")
    return df


def test_cells_and_completeness():
    df = synthetic_rows()
    assert check_complete(df, expected_rows=len(df)) == []
    cells = cell_metrics(df)
    assert len(cells) == 3 * 2 * 12 and set(cells["n_items"]) == {10}
    assert cells.loc[cells.benchmark == "gsm8k", "macro_f1"].isna().all()
    assert cells.loc[cells.benchmark == "mmlu", "macro_f1"].between(0, 1).all()


def test_check_complete_flags_problems():
    df = synthetic_rows()
    df.loc[0, "error_status"] = "timeout"
    assert any("failed" in p for p in check_complete(df, expected_rows=len(df)))


def test_anova_degrees_of_freedom_match_the_design():
    cells = cell_metrics(synthetic_rows())
    _, table = run_anova(cells)
    df = table.set_index("term")["df"]
    assert (df["Strategy (A)"], df["Temperature (B)"], df["Model size (C)"]) == (2, 1, 1)
    assert (df["A x B"], df["A x C"], df["B x C"], df["A x B x C"]) == (2, 2, 1, 2)
    assert df["Residual"] == 72 - 1 - 2 - 11                       # 72 cells - intercept - block - treatments


def test_built_in_strategy_effect_is_detected_and_art_runs():
    cells = cell_metrics(synthetic_rows())
    _, table = run_anova(cells)
    assert table.set_index("term").loc["Strategy (A)", "p_value"] < 0.05
    art = art_anova(cells)
    assert len(art) == 7 and art["p_value"].between(0, 1).all()


def test_baseline_vs_best_shapes():
    df = synthetic_rows()
    cells = cell_metrics(df)
    best = best_configuration(cells)
    assert best["prompting_strategy"] == "chain_of_thought"
    out = baseline_vs_best(cells, df, best)
    assert list(out["n_pairs"]) == [6, 30]                         # 3 benchmarks x 2 reps; 30 items


def test_rank_tests_ignore_floating_point_noise():
    """Ranks must not depend on last-digit rounding noise (seen between Linux and Windows)."""
    from src.analysis import kruskal_by_factor
    cells = cell_metrics(synthetic_rows())
    noisy = cells.copy()
    noisy["accuracy"] = noisy["accuracy"] + np.random.default_rng(1).choice([0, 1e-16, -1e-16], len(noisy))
    pd.testing.assert_frame_equal(kruskal_by_factor(cells), kruskal_by_factor(noisy))
    pd.testing.assert_frame_equal(art_anova(cells), art_anova(noisy))
