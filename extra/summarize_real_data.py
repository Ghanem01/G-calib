#!/usr/bin/env python3
"""
Aggregate real_data_runs.csv and plot the real-data figure.
This script DOES NOT rerun the experiment.

Per (dataset, model, tau), computed over the splits of each replication and then
summarized across replications (mean and standard deviation):
    rej_A_std, rej_G_std   rejection frequency, Standard evaluation
    rej_A_orc, rej_G_orc   rejection frequency, Oracle evaluation
    conc_A, conc_G         share of runs where the Standard verdict equals the
                           Oracle verdict
    only_A, only_G         runs where only A (resp. only G) rejects (Standard)
Frequencies are over repeated splits that share subjects, so they are not
independent: no binomial intervals are reported. Error bars are the standard
deviation across replications.

Outputs: real_data_summary.csv, concordance_table.tex, figure (png/pdf).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

COLOR_A = "#0072B2"
COLOR_G = "#D55E00"

MODEL_TITLES = {
    "weibull1": "Weibull (1 cov.)",
    "weibull_full": "Weibull (all cov.)",
    "rsf": "RSF",
}
DATASET_TITLES = {"metabric": "METABRIC", "flchain": "FLCHAIN", "support": "SUPPORT"}


def per_replication(runs: pd.DataFrame, alpha: float) -> pd.DataFrame:
    d = runs.loc[runs["fit_ok"]].copy()
    cols = ["p_A_std", "p_G_std", "p_A_orc", "p_G_orc"]
    d = d.dropna(subset=cols)

    for m in ("A", "G"):
        for ev in ("std", "orc"):
            d[f"rej_{m}_{ev}"] = (d[f"p_{m}_{ev}"] < alpha).astype(float)
        d[f"conc_{m}"] = (d[f"rej_{m}_std"] == d[f"rej_{m}_orc"]).astype(float)
    d["only_A"] = ((d["rej_A_std"] == 1) & (d["rej_G_std"] == 0)).astype(float)
    d["only_G"] = ((d["rej_G_std"] == 1) & (d["rej_A_std"] == 0)).astype(float)

    keys = ["dataset", "model", "tau", "repl"]
    agg = d.groupby(keys).agg(
        rej_A_std=("rej_A_std", "mean"), rej_G_std=("rej_G_std", "mean"),
        rej_A_orc=("rej_A_orc", "mean"), rej_G_orc=("rej_G_orc", "mean"),
        conc_A=("conc_A", "mean"), conc_G=("conc_G", "mean"),
        only_A=("only_A", "sum"), only_G=("only_G", "sum"),
        n_runs=("split", "count"),
        events_test=("events_test", "mean"),
        min_E_std=("min_E_std", "mean"),
        n_empty_std=("n_empty_std", "mean"),
    ).reset_index()
    return agg


def across_replications(rep: pd.DataFrame) -> pd.DataFrame:
    keys = ["dataset", "model", "tau"]
    value_cols = ["rej_A_std", "rej_G_std", "rej_A_orc", "rej_G_orc",
                  "conc_A", "conc_G"]
    g = rep.groupby(keys)
    out = g[value_cols].mean()
    sd = g[value_cols].std(ddof=1).add_suffix("_sd")
    extra = g.agg(
        only_A=("only_A", "sum"), only_G=("only_G", "sum"),
        n_runs=("n_runs", "sum"), n_repl=("repl", "nunique"),
        events_test=("events_test", "mean"),
        min_E_std=("min_E_std", "mean"),
        n_empty_std=("n_empty_std", "mean"),
    )
    return pd.concat([out, sd, extra], axis=1).reset_index()


def make_figure(summary, datasets, models, taus, alpha, width, height, path_stem):
    fig, axes = plt.subplots(
        len(datasets), len(models), figsize=(width, height),
        sharex=True, sharey=True,
    )
    axes = np.atleast_2d(axes)

    styles = (
        ("rej_A_std", COLOR_A, "--", "A-calibration"),
        ("rej_G_std", COLOR_G, "-", "G-calibration"),
        ("rej_A_orc", COLOR_A, ":", "A (oracle)"),
        ("rej_G_orc", COLOR_G, ":", "G (oracle)"),
    )

    for i, ds in enumerate(datasets):
        for j, mod in enumerate(models):
            ax = axes[i, j]
            panel = summary[(summary["dataset"] == ds) & (summary["model"] == mod)] \
                .sort_values("tau")
            for col, color, ls, label in styles:
                is_std = col.endswith("_std")
                ax.errorbar(
                    panel["tau"], panel[col],
                    yerr=panel[f"{col}_sd"] if is_std and f"{col}_sd" in panel else None,
                    color=color, linestyle=ls,
                    linewidth=1.5 if is_std else 1.1,
                    marker="o" if is_std else None, markersize=2.8,
                    elinewidth=0.8, capsize=1.5, label=label,
                )
            ax.axhline(alpha, color="0.5", linestyle=":", linewidth=0.7, zorder=0)
            ax.set_xlim(min(taus) - 8, max(taus) + 8)
            ax.set_ylim(-0.02, 1.02)
            ax.set_xticks(taus)
            ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
            ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))
            ax.tick_params(labelsize=7, length=2.5, pad=2)
            for lab in ax.get_xticklabels() + ax.get_yticklabels():
                lab.set_fontweight("bold")
            ax.grid(axis="y", alpha=0.14, linewidth=0.5)
            if i == 0:
                ax.set_title(MODEL_TITLES.get(mod, mod), fontsize=9,
                             fontweight="bold", pad=3)
            if j == len(models) - 1:
                ax.annotate(DATASET_TITLES.get(ds, ds.upper()), xy=(1.03, 0.5),
                            xycoords="axes fraction", rotation=270,
                            va="center", ha="center", fontsize=8.5,
                            fontweight="bold")
            if i == 0 and j == 0:
                ax.legend(loc="upper left", frameon=False, handlelength=2.2,
                          prop={"size": 6.0, "weight": "bold"},
                          labelspacing=0.2, borderaxespad=0.3)

    fig.supxlabel("Censoring rate (%)", fontsize=9, fontweight="bold", y=0.02)
    fig.supylabel("Rejection frequency", fontsize=9, fontweight="bold", x=0.005)
    fig.subplots_adjust(left=0.085, right=0.965, bottom=0.10, top=0.94,
                        wspace=0.08, hspace=0.12)

    path_stem.parent.mkdir(parents=True, exist_ok=True)
    for ext, kw in (("png", {"dpi": 600}), ("pdf", {})):
        fig.savefig(f"{path_stem}.{ext}", bbox_inches="tight", pad_inches=0.02, **kw)
        print("[OK]", f"{path_stem}.{ext}")
    plt.close(fig)


def concordance_table(summary, datasets, models, taus, path):
    lines = [
        r"\begin{tabular}{ll" + "c" * len(taus) + "}",
        r"\toprule",
        "Dataset & Model & " + " & ".join(rf"$\tau={t}\%$" for t in taus) + r" \\",
        r"\midrule",
    ]
    for ds in datasets:
        for k, mod in enumerate(models):
            cells = []
            for t in taus:
                r = summary[(summary["dataset"] == ds) & (summary["model"] == mod)
                            & (summary["tau"] == t)]
                if r.empty:
                    cells.append("--")
                else:
                    r = r.iloc[0]
                    cells.append(f"{100 * r['conc_A']:.0f} / {100 * r['conc_G']:.0f}")
            first = DATASET_TITLES.get(ds, ds.upper()) if k == 0 else ""
            lines.append(f"{first} & {MODEL_TITLES.get(mod, mod)} & "
                         + " & ".join(cells) + r" \\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines.append(r"\end{tabular}")
    Path(path).write_text("\n".join(lines) + "\n")
    print("[OK]", path)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--runs-csv", type=Path, required=True)
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--datasets", nargs="+", default=None)
    p.add_argument("--models", nargs="+", default=None)
    p.add_argument("--width", type=float, default=7.0)
    p.add_argument("--height", type=float, default=4.8)
    p.add_argument("--output-dir", type=Path, default=None,
                   help="default: folder of the runs CSV")
    return p.parse_args()


def main():
    args = parse_args()
    runs = pd.read_csv(args.runs_csv)
    out = args.output_dir or args.runs_csv.parent

    n_bad = int((~runs["fit_ok"]).sum())
    if n_bad:
        print(f"[WARN] {n_bad} failed fits are excluded from the summary.")

    rep = per_replication(runs, args.alpha)
    summary = across_replications(rep)

    datasets = args.datasets or [d for d in DATASET_TITLES if d in set(summary["dataset"])] \
        or sorted(summary["dataset"].unique())
    models = args.models or [m for m in MODEL_TITLES if m in set(summary["model"])]
    taus = sorted(summary["tau"].unique())

    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / "real_data_summary.csv"
    summary.to_csv(csv_path, index=False)
    print("[OK]", csv_path)

    concordance_table(summary, datasets, models, taus, out / "concordance_table.tex")
    make_figure(summary, datasets, models, taus, args.alpha, args.width,
                args.height, out / "real_data_power_figure")


if __name__ == "__main__":
    main()
