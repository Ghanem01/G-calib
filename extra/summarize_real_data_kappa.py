#!/usr/bin/env python3
"""
Aggregate real_data_kappa_runs.csv and plot the controlled-miscalibration figures.
This script DOES NOT rerun the experiment.

Uncertainty. The independent replicates are the train/test SPLITS (each one
trains a different model). For every (dataset, model, q, n, kappa) the rejection
frequency of a split is the mean over its subsamples and censoring
realizations; the summary reports the mean over splits and the standard error
(SD / sqrt(#splits)). Subsamples of one split overlap, so they are not treated
as independent.

Two figures per (dataset, model):
    kappa_<dataset>_<model>_nocens   NO censoring (all events observed): the
                                     same for every q by construction, so it is
                                     shown once; panels = sample sizes n.
    kappa_<dataset>_<model>          WITH independent censoring: rows n,
                                     columns q (oracle lines optional).

Tables:
    real_data_kappa_summary.csv   censored scenarios (A and G, standard)
    real_data_kappa_nocens.csv    uncensored scenario (A and G), with the paired
                                  difference G - A and its standard error
    kappa_gain_table.csv          G minus A averaged over kappa < 1 and over
                                  kappa > 1 separately (mean and SE over splits)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

COLOR_A = "#0072B2"
COLOR_G = "#D55E00"

MODEL_TITLES = {"weibull1": "Weibull (1 cov.)", "weibull_full": "Weibull (all cov.)",
                "rsf": "RSF"}


# ------------------------------------------------------------------
# Aggregation
# ------------------------------------------------------------------

def per_split(runs, alpha):
    d = runs.loc[runs["fit_ok"]].copy()
    d = d.dropna(subset=["p_A_std", "p_G_std", "p_A_orc", "p_G_orc"])
    for m in ("A", "G"):
        for ev in ("std", "orc"):
            d[f"rej_{m}_{ev}"] = (d[f"p_{m}_{ev}"] < alpha).astype(float)
    d["only_A"] = ((d["rej_A_std"] == 1) & (d["rej_G_std"] == 0)).astype(float)
    d["only_G"] = ((d["rej_G_std"] == 1) & (d["rej_A_std"] == 0)).astype(float)
    keys = ["dataset", "model", "q", "n", "kappa", "split"]
    return d.groupby(keys).agg(
        rej_A_std=("rej_A_std", "mean"), rej_G_std=("rej_G_std", "mean"),
        rej_A_orc=("rej_A_orc", "mean"), rej_G_orc=("rej_G_orc", "mean"),
        only_A=("only_A", "sum"), only_G=("only_G", "sum"),
        n_obs=("sub", "count"), events=("events", "mean"),
        min_E_std=("min_E_std", "mean"), n_empty_std=("n_empty_std", "mean"),
    ).reset_index()


def _mean_se(g, cols):
    mean = g[cols].mean()
    sd = g[cols].std(ddof=1)
    ns = g["split"].nunique()
    se = sd.div(np.sqrt(ns), axis=0).add_suffix("_se")
    return pd.concat([mean, se], axis=1), ns


def across_splits(ps):
    keys = ["dataset", "model", "q", "n", "kappa"]
    g = ps.groupby(keys)
    ms, ns = _mean_se(g, ["rej_A_std", "rej_G_std", "rej_A_orc", "rej_G_orc"])
    extra = g.agg(only_A=("only_A", "sum"), only_G=("only_G", "sum"),
                  events=("events", "mean"), min_E_std=("min_E_std", "mean"),
                  n_empty_std=("n_empty_std", "mean"))
    out = pd.concat([ms, extra], axis=1)
    out["n_splits"] = ns
    return out.reset_index()


def nocens_summary(ps):
    """Uncensored scenario: oracle values do not depend on q (nor on the
    censoring realization), so one q is enough."""
    o = ps[ps["q"] == ps["q"].min()].copy()
    o["diff_orc"] = o["rej_G_orc"] - o["rej_A_orc"]
    g = o.groupby(["dataset", "model", "n", "kappa"])
    ms, ns = _mean_se(g, ["rej_A_orc", "rej_G_orc", "diff_orc"])
    out = ms.rename(columns={
        "rej_A_orc": "rej_A", "rej_G_orc": "rej_G", "diff_orc": "diff_G_minus_A",
        "rej_A_orc_se": "rej_A_se", "rej_G_orc_se": "rej_G_se",
        "diff_orc_se": "diff_G_minus_A_se"})
    out["n_splits"] = ns
    return out.reset_index()


def _side_gain(df, col_g, col_a, mask):
    sub = df[mask]
    if sub.empty:
        return np.nan, np.nan
    per = sub.assign(d=sub[col_g] - sub[col_a]).groupby("split")["d"].mean()
    se = per.std(ddof=1) / np.sqrt(len(per)) if len(per) > 1 else np.nan
    return float(per.mean()), float(se)


def gain_table(ps):
    """G minus A, averaged over kappa < 1 and kappa > 1 separately (the
    difference between the statistics is odd in the count deviations)."""
    rows = []
    for (ds, mod, q, n), g in ps.groupby(["dataset", "model", "q", "n"]):
        lt, gt = g["kappa"] < 1 - 1e-9, g["kappa"] > 1 + 1e-9
        at1 = g[np.isclose(g["kappa"], 1.0)]
        row = {"dataset": ds, "model": mod, "q": q, "n": n,
               "events": g["events"].mean()}
        for tag, mask in (("lt_1", lt), ("gt_1", gt)):
            row[f"gain_{tag}"], row[f"gain_{tag}_se"] = _side_gain(
                g, "rej_G_std", "rej_A_std", mask)
            row[f"oracle_gain_{tag}"], row[f"oracle_gain_{tag}_se"] = _side_gain(
                g, "rej_G_orc", "rej_A_orc", mask)
        row["A_at_kappa_1"] = at1["rej_A_std"].mean() if len(at1) else np.nan
        row["G_at_kappa_1"] = at1["rej_G_std"].mean() if len(at1) else np.nan
        row["only_A"], row["only_G"] = g["only_A"].sum(), g["only_G"].sum()
        rows.append(row)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------
# Figures
# ------------------------------------------------------------------

def _style_axes(ax, kappas, alpha):
    ax.axvline(1.0, color="0.5", linestyle=":", linewidth=0.7, zorder=0)
    ax.axhline(alpha, color="0.5", linestyle=":", linewidth=0.7, zorder=0)
    ax.set_xlim(min(kappas) - 0.08, max(kappas) + 0.08)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xticks(kappas)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))
    ax.tick_params(labelsize=6.5, length=2.5, pad=2)
    for lab in ax.get_xticklabels() + ax.get_yticklabels():
        lab.set_fontweight("bold")
    ax.grid(axis="y", alpha=0.14, linewidth=0.5)


def _save(fig, stem):
    stem.parent.mkdir(parents=True, exist_ok=True)
    for ext, kw in (("png", {"dpi": 600}), ("pdf", {})):
        fig.savefig(f"{stem}.{ext}", bbox_inches="tight", pad_inches=0.02, **kw)
        print("[OK]", f"{stem}.{ext}")
    plt.close(fig)


def _legend(fig, oracle, size):
    handles = [
        Line2D([0], [0], color=COLOR_A, ls="--", marker="o", ms=3, lw=1.5,
               label="A-calibration"),
        Line2D([0], [0], color=COLOR_G, ls="-", marker="o", ms=3, lw=1.6,
               label="G-calibration"),
    ]
    if oracle:
        handles += [
            Line2D([0], [0], color=COLOR_A, ls=":", lw=1.2, label="A (no censoring)"),
            Line2D([0], [0], color=COLOR_G, ls=":", lw=1.2, label="G (no censoring)"),
        ]
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), frameon=False,
               prop={"size": size, "weight": "bold"}, bbox_to_anchor=(0.5, 1.0),
               handlelength=2.0, columnspacing=1.4)


XLAB = r"Perturbation $\kappa$  ($\widehat S_\kappa=\widehat S^{\,\kappa}$)"


def make_figure_nocens(nc, dataset, model, alpha, layout, width, height, stem):
    d = nc[(nc["dataset"] == dataset) & (nc["model"] == model)]
    ns = sorted(d["n"].unique())
    kappas = sorted(d["kappa"].unique())
    if not ns:
        return
    rows_layout = layout == "rows"
    nr, nc_ = (len(ns), 1) if rows_layout else (1, len(ns))
    fig, axes = plt.subplots(nr, nc_, figsize=(width, height),
                             sharex=True, sharey=True)
    axes = np.atleast_1d(axes).ravel()

    for ax, n in zip(axes, ns):
        p = d[d["n"] == n].sort_values("kappa")
        ax.errorbar(p["kappa"], p["rej_A"], yerr=p["rej_A_se"], color=COLOR_A,
                    linestyle="--", linewidth=1.5, marker="o", markersize=2.8,
                    elinewidth=0.8, capsize=1.5)
        ax.errorbar(p["kappa"], p["rej_G"], yerr=p["rej_G_se"], color=COLOR_G,
                    linestyle="-", linewidth=1.6, marker="o", markersize=2.8,
                    elinewidth=0.8, capsize=1.5)
        _style_axes(ax, kappas, alpha)
        if rows_layout:
            ax.annotate(f"n = {n}", xy=(1.03, 0.5), xycoords="axes fraction",
                        rotation=270, va="center", ha="center",
                        fontsize=7.5, fontweight="bold")
        else:
            ax.set_title(f"n = {n}", fontsize=8.5, fontweight="bold", pad=3)

    _legend(fig, oracle=False, size=6.8)
    fig.supxlabel(XLAB, fontsize=8, fontweight="bold", y=0.0)
    fig.supylabel("Rejection frequency", fontsize=8, fontweight="bold", x=0.0)
    if rows_layout:
        fig.subplots_adjust(left=0.2, right=0.9, bottom=0.14, top=0.90, hspace=0.12)
    else:
        fig.subplots_adjust(left=0.075, right=0.995, bottom=0.2, top=0.82, wspace=0.08)
    _save(fig, stem)


def make_figure(summary, dataset, model, alpha, oracle_lines, width, height, stem):
    d = summary[(summary["dataset"] == dataset) & (summary["model"] == model)]
    ns, qs = sorted(d["n"].unique()), sorted(d["q"].unique())
    kappas = sorted(d["kappa"].unique())
    if not ns or not qs:
        return

    fig, axes = plt.subplots(len(ns), len(qs), figsize=(width, height),
                             sharex=True, sharey=True)
    axes = np.atleast_2d(axes)
    for i, n in enumerate(ns):
        for j, q in enumerate(qs):
            ax = axes[i, j]
            p = d[(d["n"] == n) & (d["q"] == q)].sort_values("kappa")
            if oracle_lines:
                for col, color in (("rej_A_orc", COLOR_A), ("rej_G_orc", COLOR_G)):
                    ax.plot(p["kappa"], p[col], color=color, linestyle=":", linewidth=1.0)
            for col, color, ls, lw in (("rej_A_std", COLOR_A, "--", 1.5),
                                       ("rej_G_std", COLOR_G, "-", 1.6)):
                ax.errorbar(p["kappa"], p[col], yerr=p[f"{col}_se"], color=color,
                            linestyle=ls, linewidth=lw, marker="o", markersize=2.8,
                            elinewidth=0.8, capsize=1.5)
            _style_axes(ax, kappas, alpha)
            if i == 0:
                ax.set_title(f"{q}% censoring", fontsize=8.5, fontweight="bold", pad=3)
            if j == len(qs) - 1:
                ax.annotate(f"n = {n}", xy=(1.04, 0.5), xycoords="axes fraction",
                            rotation=270, va="center", ha="center",
                            fontsize=8.5, fontweight="bold")

    _legend(fig, oracle=oracle_lines, size=7)
    fig.supxlabel(XLAB, fontsize=9, fontweight="bold", y=0.01)
    fig.supylabel("Rejection frequency", fontsize=9, fontweight="bold", x=0.005)
    fig.subplots_adjust(left=0.085, right=0.965, bottom=0.10, top=0.89,
                        wspace=0.08, hspace=0.12)
    _save(fig, stem)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--runs-csv", type=Path, nargs="+", required=True)
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--datasets", nargs="+", default=None)
    p.add_argument("--models", nargs="+", default=None)
    p.add_argument("--oracle-lines", action="store_true",
                   help="also draw the no-censoring curves in the censored figure")
    p.add_argument("--width", type=float, default=7.0)
    p.add_argument("--height", type=float, default=4.6)
    p.add_argument("--nocens-layout", choices=["cols", "rows"], default="cols",
                   help="cols: 1 x 3 panels (full width); rows: 3 x 1 (one column)")
    p.add_argument("--nocens-width", type=float, default=None)
    p.add_argument("--nocens-height", type=float, default=None)
    p.add_argument("--output-dir", type=Path, default=None)
    return p.parse_args()


def main():
    args = parse_args()
    runs = pd.concat([pd.read_csv(f) for f in args.runs_csv], ignore_index=True)
    if "q" not in runs.columns and "tau" in runs.columns:   # older runs files
        runs = runs.rename(columns={"tau": "q"})
    out = args.output_dir or args.runs_csv[0].parent

    n_bad = int(runs["fit_ok"].eq(False).sum())
    if n_bad:
        print(f"[WARN] {n_bad} failed fits are excluded from the summary.")
    key = ["dataset", "model", "split", "q", "repl", "n", "sub", "kappa"]
    n_dup = int(runs.duplicated(subset=key).sum())
    if n_dup:
        print(f"[WARN] {n_dup} duplicated rows dropped (first kept).")
        runs = runs.drop_duplicates(subset=key, keep="first")

    ps = per_split(runs, args.alpha)
    summary = across_splits(ps)
    nocens = nocens_summary(ps)
    gains = gain_table(ps)

    out.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out / "real_data_kappa_summary.csv", index=False)
    nocens.to_csv(out / "real_data_kappa_nocens.csv", index=False)
    gains.to_csv(out / "kappa_gain_table.csv", index=False)
    for name in ("real_data_kappa_summary.csv", "real_data_kappa_nocens.csv",
                 "kappa_gain_table.csv"):
        print("[OK]", out / name)
    print(f"[INFO] splits per cell: {int(summary['n_splits'].min())}"
          f"-{int(summary['n_splits'].max())}")

    datasets = args.datasets or sorted(summary["dataset"].unique())
    models = args.models or [m for m in MODEL_TITLES if m in set(summary["model"])]
    nw = args.nocens_width or (7.0 if args.nocens_layout == "cols" else 3.25)
    nh = args.nocens_height or (2.5 if args.nocens_layout == "cols" else 3.3)
    for ds in datasets:
        for mod in models:
            make_figure_nocens(nocens, ds, mod, args.alpha, args.nocens_layout,
                               nw, nh, out / f"kappa_{ds}_{mod}_nocens")
            make_figure(summary, ds, mod, args.alpha, args.oracle_lines,
                        args.width, args.height, out / f"kappa_{ds}_{mod}")


if __name__ == "__main__":
    main()
