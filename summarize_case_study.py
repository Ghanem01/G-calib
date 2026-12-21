#!/usr/bin/env python3
"""
Summarize case_study_runs.csv (does not rerun the experiment).

Per (dataset, model), over the splits:
  - mean p-value of A- and G-calibration (and standard error over splits),
    rejection rates at alpha, share of splits with the same A/G decision,
    share where only A (only G) rejects, smallest expected count;
  - mean C-index, mean IBS, mean IBS of the Kaplan-Meier reference, and the
    skill 1 - IBS / IBS_KM (positive: better than the uninformative reference);
  - the same metrics split by the decision of each test (rejected / accepted).
All splits come from the same dataset, so the standard errors only reflect the
variability due to the split, not the uncertainty about the population.

Outputs: case_study_summary.csv and case_study_table.tex
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

MODEL_TITLES = {"weibull1": "Weibull (1 cov.)", "weibull_full": "Weibull (all cov.)",
                "rsf": "RSF"}
DATASET_TITLES = {"metabric": "METABRIC", "pbc": "PBC", "support": "SUPPORT",
                  "nacd": "NACD", "flchain": "FLCHAIN", "gbmlgg": "GBMLGG"}


def se(x):
    x = pd.Series(x).dropna()
    return float(x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else np.nan


def summarize(runs, alpha):
    d = runs.loc[runs["fit_ok"]].dropna(subset=["p_A", "p_G"]).copy()
    d["skill"] = 1.0 - d["ibs"] / d["ibs_km"]
    rows = []
    for (ds, model), g in d.groupby(["dataset", "model"]):
        rA, rG = g["p_A"] < alpha, g["p_G"] < alpha
        r = {"dataset": ds, "model": model, "n_splits": len(g),
             "n_test": g["n_test"].mean(), "events_test": g["events_test"].mean(),
             "min_E": g["min_E"].mean(), "n_empty": g["n_empty"].mean(),
             "mean_p_A": g["p_A"].mean(), "mean_p_A_se": se(g["p_A"]),
             "mean_p_G": g["p_G"].mean(), "mean_p_G_se": se(g["p_G"]),
             "reject_A": float(rA.mean()), "reject_G": float(rG.mean()),
             "diff_p_G_minus_A": float((g["p_G"] - g["p_A"]).mean()),
             "diff_p_se": se(g["p_G"] - g["p_A"]),
             "only_A": float((rA & ~rG).mean()), "only_G": float((rG & ~rA).mean()),
             "agree_A_G": float((rA == rG).mean()),
             "c_index": g["c_index"].mean(), "c_index_se": se(g["c_index"]),
             "ibs": g["ibs"].mean(), "ibs_se": se(g["ibs"]),
             "ibs_km": g["ibs_km"].mean(), "skill": g["skill"].mean()}
        for tag, mask in (("A", rA), ("G", rG)):
            for lab, m in (("rej", mask), ("acc", ~mask)):
                r[f"c_index_{tag}_{lab}"] = g.loc[m, "c_index"].mean() if m.any() else np.nan
                r[f"ibs_{tag}_{lab}"] = g.loc[m, "ibs"].mean() if m.any() else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


def latex_table(s, datasets, path):
    lines = [r"\begin{tabular}{llccccc}", r"\toprule",
             r"Dataset & Model & C-index & IBS & \Acal{} (\%) & \Gcal{} (\%) & Agree (\%) \\",
             r"\midrule"]
    for ds in datasets:
        sub = s[s["dataset"] == ds]
        for i, mod in enumerate(m for m in MODEL_TITLES if m in set(sub["model"])):
            r = sub[sub["model"] == mod].iloc[0]
            first = DATASET_TITLES.get(ds, ds.upper()) if i == 0 else ""
            lines.append(f"{first} & {MODEL_TITLES[mod]} & {r['c_index']:.3f} & "
                         f"{r['ibs']:.3f} & {100 * r['reject_A']:.0f} & "
                         f"{100 * r['reject_G']:.0f} & {100 * r['agree_A_G']:.0f} \\\\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines.append(r"\end{tabular}")
    Path(path).write_text("\n".join(lines) + "\n")
    print("[OK]", path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs-csv", type=Path, nargs="+", required=True)
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--datasets", nargs="+", default=None,
                   help="datasets (and order) for the LaTeX table")
    p.add_argument("--output-dir", type=Path, default=None)
    a = p.parse_args()
    runs = pd.concat([pd.read_csv(f) for f in a.runs_csv], ignore_index=True)
    out = a.output_dir or a.runs_csv[0].parent
    s = summarize(runs, a.alpha)
    order = [d for d in (a.datasets or list(DATASET_TITLES)) if d in set(s["dataset"])]
    order += [d for d in s["dataset"].unique() if d not in order]
    s["_o"] = s["dataset"].map({d: i for i, d in enumerate(order)})
    s["_m"] = s["model"].map({m: i for i, m in enumerate(MODEL_TITLES)})
    s = s.sort_values(["_o", "_m"]).drop(columns=["_o", "_m"])
    out.mkdir(parents=True, exist_ok=True)
    s.to_csv(out / "case_study_summary.csv", index=False)
    print("[OK]", out / "case_study_summary.csv")
    latex_table(s, order, out / "case_study_table.tex")
    n_bad = int((~runs["fit_ok"]).sum())
    if n_bad:
        print(f"[WARN] {n_bad} failed fits are excluded from the summary.")


if __name__ == "__main__":
    main()
