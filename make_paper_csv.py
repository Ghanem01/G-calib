#!/usr/bin/env python3
"""
Compact summary of the real-data case study, for the paper.

Reads one or more case_study_runs.csv files (e.g. the "small" and "large" runs),
does not rerun anything, and writes two small CSV files:

  paper_main.csv      one row per (dataset, model):
                        n_splits, n_test, events_test, min_E, n_empty,
                        reject_A_pct, reject_G_pct (+ standard errors over splits),
                        mean_p_A, mean_p_G, p_diff (G - A) and its SE,
                        agree_pct, only_A_pct, only_G_pct,
                        c_index, ibs (+ standard errors over splits)
  paper_datasets.csv  one row per dataset: n, events, censoring, test size, splits

Both tables are also printed, so that they can be copied as plain text.

Standard errors are over the random splits only: all splits come from the same
patients, so they do not measure uncertainty about the population.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

REQUIRED = {"dataset", "model", "split", "n_train", "n_test", "events_train",
            "events_test", "fit_ok", "p_A", "p_G", "min_E", "n_empty",
            "c_index", "ibs"}


TEXT_COLS = {"dataset", "model", "error"}
BOOL_COLS = {"fit_ok", "converged"}


def read_runs(path: Path) -> pd.DataFrame:
    """Read a case_study_runs.csv, tolerating padding spaces around the fields
    (e.g. a file saved after 'align columns' in an editor)."""
    d = pd.read_csv(path, skipinitialspace=True, dtype=str, keep_default_na=True)
    d.columns = d.columns.astype(str).str.strip()
    for c in d.columns:
        d[c] = d[c].str.strip()
        if c in TEXT_COLS:
            continue
        if c in BOOL_COLS:
            d[c] = d[c].str.lower().isin(["true", "1"])
        else:
            d[c] = pd.to_numeric(d[c], errors="coerce")
    return d


def se_mean(x) -> float:
    x = pd.Series(x).dropna()
    return float(x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-csv", type=Path, nargs="+", required=True)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--datasets", nargs="+", default=None,
                    help="order of the datasets in the output")
    ap.add_argument("--output-dir", type=Path, default=None)
    ap.add_argument("--digits", type=int, default=4)
    a = ap.parse_args()

    frames, bad = [], False
    for f in a.runs_csv:
        d = read_runs(f)
        miss = REQUIRED - set(d.columns)
        print(f"[INFO] {f}: {len(d)} rows, {len(d.columns)} columns")
        if miss:
            bad = True
            print(f"[ERROR] {f} is not a case_study_runs.csv written by "
                  f"run_real_data_case_study.py: missing {sorted(miss)}")
            print(f"        columns found: {list(d.columns)[:20]}")
        frames.append(d)
    if bad:
        raise SystemExit("[ERROR] check the path(s) above (an older file with the "
                         "same name, or another experiment?).")
    runs = pd.concat(frames, ignore_index=True)
    dup = runs.duplicated(["dataset", "model", "split"])
    if dup.any():
        print(f"[WARN] {int(dup.sum())} duplicated (dataset, model, split) rows "
              "(same dataset in several files?): keeping the first.")
        runs = runs.loc[~dup]

    out = a.output_dir or (a.runs_csv[0].parent / "paper")
    out.mkdir(parents=True, exist_ok=True)

    order = a.datasets or list(dict.fromkeys(runs["dataset"]))
    order = [d for d in order if d in set(runs["dataset"])]
    model_order = [m for m in ("weibull1", "weibull_full", "rsf")
                   if m in set(runs["model"])]

    rows = []
    for ds in order:
        for mod in model_order:
            allg = runs[(runs["dataset"] == ds) & (runs["model"] == mod)]
            g = allg[allg["fit_ok"].astype(bool)].dropna(subset=["p_A", "p_G"])
            if g.empty:
                continue
            rA, rG = (g["p_A"] < a.alpha), (g["p_G"] < a.alpha)
            n = len(g)
            diff = g["p_G"] - g["p_A"]
            rows.append({
                "dataset": ds, "model": mod, "n_splits": n,
                "n_failed": int(len(allg) - n),
                "n_test": g["n_test"].mean(), "events_test": g["events_test"].mean(),
                "min_E": g["min_E"].mean(), "n_empty": g["n_empty"].mean(),
                "reject_A_pct": 100 * rA.mean(), "reject_G_pct": 100 * rG.mean(),
                "reject_A_se_pct": 100 * np.sqrt(rA.mean() * (1 - rA.mean()) / n),
                "reject_G_se_pct": 100 * np.sqrt(rG.mean() * (1 - rG.mean()) / n),
                "mean_p_A": g["p_A"].mean(), "mean_p_G": g["p_G"].mean(),
                "p_diff_G_minus_A": diff.mean(), "p_diff_se": se_mean(diff),
                "agree_pct": 100 * (rA == rG).mean(),
                "only_A_pct": 100 * (rA & ~rG).mean(),
                "only_G_pct": 100 * (rG & ~rA).mean(),
                "c_index": g["c_index"].mean(), "c_index_se": se_mean(g["c_index"]),
                "ibs": g["ibs"].mean(), "ibs_se": se_mean(g["ibs"]),
            })
    main_df = pd.DataFrame(rows)

    drows = []
    for ds in order:
        d = runs[runs["dataset"] == ds]
        n_tot = int((d["n_train"] + d["n_test"]).iloc[0])
        ev_tot = int((d["events_train"] + d["events_test"]).iloc[0])
        drows.append({"dataset": ds, "n": n_tot, "events": ev_tot,
                      "censoring_pct": 100 * (1 - ev_tot / n_tot),
                      "n_train": int(d["n_train"].iloc[0]),
                      "n_test": int(d["n_test"].iloc[0]),
                      "events_test_mean": d["events_test"].mean(),
                      "splits": int(d["split"].nunique()),
                      "models": ",".join(sorted(d["model"].unique()))})
    ds_df = pd.DataFrame(drows)

    main_df.round(a.digits).to_csv(out / "paper_main.csv", index=False)
    ds_df.round(a.digits).to_csv(out / "paper_datasets.csv", index=False)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 50)
    print("\n=== paper_datasets.csv ===")
    print(ds_df.round(2).to_string(index=False))
    print("\n=== paper_main.csv ===")
    print(main_df.round(3).to_string(index=False))
    print("\n[OK]", out / "paper_main.csv")
    print("[OK]", out / "paper_datasets.csv")
    bad = int(main_df["n_failed"].sum()) if len(main_df) else 0
    if bad:
        print(f"[WARN] {bad} failed fits are excluded from the means.")


if __name__ == "__main__":
    main()
