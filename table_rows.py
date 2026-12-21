#!/usr/bin/env python3
"""
Rows of the appendix table "variability across splits" for the real-data
experiment, from case_study_runs.csv file(s):

  C-index and IBS : mean over the splits and (in parentheses) the standard
                    deviation across splits;
  rejection rates : % of splits with p < alpha, and the Monte Carlo standard
                    error sqrt(p(1-p)/n_splits) after "$\\pm$".

    python table_rows.py --runs-csv outputs/case_study_small/case_study_runs.csv --datasets pbc nacd
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

TEXT, BOOL = {"dataset", "model", "error"}, {"fit_ok", "converged"}
NAMES = {"pbc": "PBC", "nacd": "NACD", "metabric": "METABRIC", "support": "SUPPORT", "flchain": "FLCHAIN"}
MODELS = [("weibull1", "Weibull-1"), ("weibull_full", "Weibull-all"), ("rsf", "RSF")]


def read_runs(path):
    d = pd.read_csv(path, skipinitialspace=True, dtype=str)
    d.columns = d.columns.astype(str).str.strip()
    for c in d.columns:
        d[c] = d[c].str.strip()
        if c in TEXT:
            continue
        d[c] = d[c].str.lower().isin(["true", "1"]) if c in BOOL else pd.to_numeric(d[c], errors="coerce")
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-csv", type=Path, nargs="+", required=True)
    ap.add_argument("--datasets", nargs="+", default=["pbc", "nacd"])
    ap.add_argument("--alpha", type=float, default=0.05)
    a = ap.parse_args()
    runs = pd.concat([read_runs(f) for f in a.runs_csv], ignore_index=True)
    runs = runs[runs["fit_ok"]].dropna(subset=["p_A", "p_G", "c_index", "ibs"])

    lines, se_all, sdc, sdi, nspl = [], [], [], [], set()
    for k, ds in enumerate(a.datasets):
        for j, (mod, label) in enumerate(MODELS):
            g = runs[(runs["dataset"] == ds) & (runs["model"] == mod)]
            if g.empty:
                continue
            n = len(g); nspl.add(n)
            rA, rG = 100 * (g["p_A"] < a.alpha).mean(), 100 * (g["p_G"] < a.alpha).mean()
            seA, seG = np.sqrt(rA * (100 - rA) / n), np.sqrt(rG * (100 - rG) / n)
            se_all += [seA, seG]
            c, c_sd = g["c_index"].mean(), g["c_index"].std(ddof=1)
            i, i_sd = g["ibs"].mean(), g["ibs"].std(ddof=1)
            sdc.append(c_sd); sdi.append(i_sd)
            first = NAMES.get(ds, ds.upper()) if j == 0 else ""
            lines.append(f"{first} & {label} & {c:.3f} ({c_sd:.3f}) & {i:.3f} ({i_sd:.3f}) & "
                         f"{rA:.1f} $\\pm$ {seA:.1f} & {rG:.1f} $\\pm$ {seG:.1f} \\\\")
        if k < len(a.datasets) - 1:
            lines.append(r"\midrule")
    print("\n".join(lines))
    print(f"\n% splits per setting: {sorted(nspl)}")
    print(f"% max Monte Carlo SE of the rejection rates: {max(se_all):.1f} points  (use it in the caption of the main table)")
    print(f"% SD across splits: C-index {min(sdc):.3f}-{max(sdc):.3f}, IBS {min(sdi):.3f}-{max(sdi):.3f}")


if __name__ == "__main__":
    main()
