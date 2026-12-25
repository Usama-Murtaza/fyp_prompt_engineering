"""Sensitivity analysis: would a more lenient answer parser change any conclusion?

    python scripts/rescore_lenient.py

The frozen STRICT results remain the official results; nothing in results/raw or results/exp2/raw
is changed. Answers the strict parser accepted keep their strict score. Only answers it could NOT
read (no "Answer:" marker, or an invalid value) are re-read with looser rules fixed in advance:
  multiple choice: the last phrase like "the answer is C" / "correct answer: (C)" / "option C",
                   or a final line that is only a letter ("C", "(C)", "C.", "**C**");
  GSM8K:           the last number in the response (a common lenient rule for GSM8K).
Then the planned analyses are re-run and the hypothesis verdicts compared with the strict ones.
Writes results/sensitivity/*.csv and reports/sensitivity_lenient.md.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
from src.analysis import gee_item_level, run_anova  # noqa: E402
from src.metrics import cell_metrics, load_results  # noqa: E402

PHRASE = re.compile(r"(?:answer\s*(?:is|would be|:)|option)\s*:?\s*\**\(?\s*([A-E])\s*\)?(?![A-Za-z0-9])", re.IGNORECASE)
LONE = re.compile(r"^[\s*_`(\[]*([A-E])[\s*_`).\]:]*$")
NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def lenient_mc(text: str, n_options: int):
    letters = "ABCDE"[:n_options]
    hits = [m.group(1).upper() for m in PHRASE.finditer(text)]
    lines = [ln for ln in text.strip().splitlines() if ln.strip()]
    if lines:
        m = LONE.match(lines[-1])
        if m:
            hits.append(m.group(1).upper())
    hits = [h for h in hits if h in letters]
    return hits[-1] if hits else None


def lenient_number(text: str):
    nums = NUMBER.findall(text.replace("$", ""))
    if not nums:
        return None
    try:
        return float(nums[-1].replace(",", ""))
    except ValueError:
        return None


def rescore(df: pd.DataFrame, raw_path: Path) -> pd.DataFrame:
    responses = {}
    with open(raw_path, encoding="utf-8") as f:
        for line in f:
            j = json.loads(line)
            responses[j["observation_id"]] = j["response"]
    out = df.copy()
    out["correctness_strict"] = out["correctness"].astype(int)
    out["rescued"] = False
    for i in out.index[out["parse_status"] != "ok"]:
        row = out.loc[i]
        text = responses.get(row["observation_id"], "")
        if row["benchmark"] == "gsm8k":
            v = lenient_number(text)
            ok = v is not None and abs(v - float(row["gold_answer"])) < 1e-9
        else:
            n = 5 if row["benchmark"] == "commonsenseqa" else 4
            v = lenient_mc(text, n)
            ok = v is not None and v == str(row["gold_answer"])
        if v is not None:
            out.at[i, "rescued"] = True
        out.at[i, "correctness"] = int(ok)
    out["correctness"] = out["correctness"].astype(int)
    return out


def exp1(lines: list, tables: Path) -> None:
    strict = load_results(PROJECT_ROOT / "results" / "raw" / "main_results.csv")
    len_ = rescore(strict, PROJECT_ROOT / "results" / "raw" / "main_results_raw.jsonl")
    changed = int((len_["correctness"] != len_["correctness_strict"]).sum())
    rows = []
    for name, d in (("strict", strict), ("lenient", len_)):
        _, a = run_anova(cell_metrics(d))
        a = a.set_index("term")
        g = gee_item_level(d).set_index("term")
        for term in ("Strategy (A)", "Temperature (B)", "Model size (C)", "A x C"):
            rows.append({"parser": name, "term": term, "F": a.loc[term, "F"], "anova_p": a.loc[term, "p_value"],
                         "partial_eta_sq": a.loc[term, "partial_eta_sq"],
                         "gee_p": g.loc[term, "p_value"] if term in g.index else np.nan})
    t = pd.DataFrame(rows)
    t.to_csv(tables / "exp1_strict_vs_lenient.csv", index=False)
    acc = (len_.assign(strict=len_["correctness_strict"])
           .groupby(["prompting_strategy", "model_size"])[["strict", "correctness"]].mean().mul(100).round(1)
           .rename(columns={"correctness": "lenient"}).reset_index())
    acc.to_csv(tables / "exp1_accuracy_strict_vs_lenient.csv", index=False)
    lines += ["## Experiment 1", "",
              f"Answers the strict parser could not read: {int((strict.parse_status != 'ok').sum())}; "
              f"re-read by the lenient rules: {int(len_['rescued'].sum())}; score changed (wrong -> right): {changed} "
              f"({changed / len(strict):.2%} of 21,600).", "", md(t.round(4)), "", md(acc), ""]
    verdict = lambda p: "significant" if p < 0.05 else "not significant"  # noqa: E731
    for term in ("Strategy (A)", "Temperature (B)", "Model size (C)", "A x C"):
        s, l_ = t[(t.parser == "strict") & (t.term == term)].iloc[0], t[(t.parser == "lenient") & (t.term == term)].iloc[0]
        same = verdict(s.anova_p) == verdict(l_.anova_p)
        lines.append(f"- {term}: ANOVA {verdict(s.anova_p)} (strict) vs {verdict(l_.anova_p)} (lenient) -> "
                     f"{'same verdict' if same else 'VERDICT CHANGES'}")
    lines.append("")


def exp2(lines: list, tables: Path) -> None:
    import analyse_exp2 as a2
    strict = a2.load(PROJECT_ROOT / "results" / "exp2" / "raw" / "exp2_results.csv")
    len_ = rescore(strict, PROJECT_ROOT / "results" / "exp2" / "raw" / "exp2_results_raw.jsonl")
    changed = int((len_["correctness"] != len_["correctness_strict"]).sum())
    rows = []
    for name, d in (("strict", strict), ("lenient", len_)):
        an, _ = a2.two_way_anova(a2.cells(d))
        an = an.set_index("term")
        g = a2.gee(d).set_index("term")
        for term in ("Number of examples (k)", "Model size", "k x model size"):
            rows.append({"parser": name, "term": term, "F": an.loc[term, "F"], "anova_p": an.loc[term, "p_value"],
                         "partial_eta_sq": an.loc[term, "partial_eta_sq"], "gee_p": g.loc[term, "p_value"]})
    t = pd.DataFrame(rows)
    t.to_csv(tables / "exp2_strict_vs_lenient.csv", index=False)
    acc = (len_.assign(strict=len_["correctness_strict"])
           .groupby(["k", "model_size"])[["strict", "correctness"]].mean().mul(100).round(1)
           .rename(columns={"correctness": "lenient"}).reset_index())
    acc.to_csv(tables / "exp2_accuracy_strict_vs_lenient.csv", index=False)
    lines += ["## Experiment 2", "",
              f"Answers the strict parser could not read: {int((strict.parse_status != 'ok').sum())}; "
              f"re-read by the lenient rules: {int(len_['rescued'].sum())}; score changed (wrong -> right): {changed} "
              f"({changed / len(strict):.2%} of 4,800).", "", md(t.round(6)), "", md(acc), ""]
    for term in ("Number of examples (k)", "k x model size"):
        s, l_ = t[(t.parser == "strict") & (t.term == term)].iloc[0], t[(t.parser == "lenient") & (t.term == term)].iloc[0]
        same = (s.anova_p < 0.05) == (l_.anova_p < 0.05)
        lines.append(f"- {term}: p = {s.anova_p:.3g} (strict) vs {l_.anova_p:.3g} (lenient) -> "
                     f"{'same verdict' if same else 'VERDICT CHANGES'}")
    lines.append("")


def md(df: pd.DataFrame) -> str:
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    rule = "| " + " | ".join("---" for _ in df.columns) + " |"
    body = ["| " + " | ".join("" if pd.isna(v) else str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join([head, rule] + body)


def main() -> int:
    tables = PROJECT_ROOT / "results" / "sensitivity"
    tables.mkdir(parents=True, exist_ok=True)
    lines = ["# Sensitivity analysis: strict vs lenient answer parsing (generated by scripts/rescore_lenient.py)", "",
             "The strict results are the official, pre-registered results. Lenient re-scoring only re-reads answers "
             "the strict parser could not read.", ""]
    exp1(lines, tables)
    exp2(lines, tables)
    out = PROJECT_ROOT / "reports" / "sensitivity_lenient.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(l_ for l_ in lines if l_.startswith(("-", "Answers", "##"))))
    print(f"\nWrote {out} and tables in {tables}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
