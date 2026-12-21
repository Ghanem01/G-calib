#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Combined power-vs-censoring figure, rows = n, columns = misspecification type.

    Any subset of the three experiments can be plotted (at least one):
    omitted covariates | fixed lambda | non-proportional hazards (frozen PH model)
    1-2 columns: sized for a SINGLE column of the AISTATS two-column layout
                 (~3.25 in wide)
    3 columns:   full width (~7 in), font sizes scaled by --font-scale

    rows    : n = 50, 100, 500 (labels on the left)
    legend  : first row, last column (the emptiest panel)

This script DOES NOT rerun simulations; it only reads the summary CSV files.
Layout is defined in inches, so --width/--height keep margins and label
positions consistent.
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

# margins and label positions, in inches (for font-scale 1)
LEFT_IN = 0.6      # "Power" label + row labels (n = ...) + y tick labels
RIGHT_IN = 0.04
TOP_IN = 0.21       # column titles
BOTTOM_IN = 0.37    # x tick labels + x label
WSPACE = 0.07
HSPACE = 0.13
N_LABEL_X = 0.275
POWER_LABEL_X = 0.065
XLABEL_Y = 0.075

# font sizes (for font-scale 1)
TICK_SIZE = 5.8
TITLE_SIZE = 6.8
LABEL_SIZE = 7.0
LEGEND_SIZE = 5.6


def validate_summary(df, name):
    required = {
        "mechanism",
        "n",
        "target_censoring_percent",
        "method",
        "rejection_probability",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{name} is missing columns: {sorted(missing)}")


def band_limits(curve):
    if {"ci95_low", "ci95_high"} <= set(curve.columns):
        return curve["ci95_low"].to_numpy(), curve["ci95_high"].to_numpy()
    if "mcse" in curve.columns:
        p = curve["rejection_probability"].to_numpy()
        se = curve["mcse"].to_numpy()
        return np.clip(p - 1.96 * se, 0, 1), np.clip(p + 1.96 * se, 0, 1)
    return None


def plot_panel(ax, panel, sc, show_legend=False, bands=False):
    lw = min(sc, 1.2)
    for method, color, linestyle, linewidth, label in (
        ("A", COLOR_A, "--", 1.25, "A-calibration"),
        ("G", COLOR_G, "-", 1.35, "G-calibration"),
    ):
        curve = panel.loc[panel["method"] == method].sort_values(
            "target_censoring_percent"
        )
        if curve.empty:
            continue

        x = curve["target_censoring_percent"].to_numpy()

        if bands:
            limits = band_limits(curve)
            if limits is not None:
                ax.fill_between(
                    x, limits[0], limits[1],
                    color=color, alpha=0.15, linewidth=0, zorder=1,
                )

        ax.plot(
            x,
            curve["rejection_probability"],
            color=color,
            linestyle=linestyle,
            linewidth=linewidth * lw,
            label=label,
            zorder=2,
        )

    ax.set_xlim(-1, 96)
    ax.set_ylim(0.0, 1.0)
    ax.set_xticks([0, 20, 40, 60, 80])
    ax.set_yticks([0.0, 0.25, 0.50, 0.75, 1.0])
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))
    ax.tick_params(axis="both", labelsize=TICK_SIZE * sc, length=2.0 * sc,
                   pad=1.5, width=0.6)
    for spine in ax.spines.values():
        spine.set_linewidth(0.7)
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_fontweight("bold")
    ax.grid(axis="y", alpha=0.14, linewidth=0.4)

    if show_legend:
        ax.legend(
            loc="upper right",
            frameon=False,
            handlelength=2.0,
            handletextpad=0.4,
            borderaxespad=0.25,
            labelspacing=0.15,
            prop={"size": LEGEND_SIZE * sc, "weight": "bold"},
        )


def plot_combined(
    frames,
    mechanism,
    sample_sizes,
    output_dir,
    output_name,
    width,
    height,
    bands,
    sc,
    wspace=WSPACE,
    hspace=HSPACE,
):
    """frames: list of (column title, summary DataFrame)."""
    ncol = len(frames)
    data = [(title, df.loc[df["mechanism"] == mechanism]) for title, df in frames]

    fig, axes = plt.subplots(
        len(sample_sizes),
        ncol,
        figsize=(width, height),
        sharex=True,
        sharey=True,
    )
    axes = np.atleast_2d(axes)

    for i, n in enumerate(sample_sizes):
        for j, (title, df) in enumerate(data):
            plot_panel(
                axes[i, j],
                df.loc[df["n"] == n],
                sc,
                show_legend=(i == 0 and j == ncol - 1),   # legend: row 1, last column
                bands=bands,
            )

    for j, (title, _) in enumerate(data):
        axes[0, j].set_title(title, fontsize=TITLE_SIZE * sc,
                             fontweight="bold", pad=2.5)

    left, top, bottom = LEFT_IN * sc, TOP_IN * sc, BOTTOM_IN * sc
    fig.subplots_adjust(
        left=left / width,
        right=1.0 - RIGHT_IN / width,
        bottom=bottom / height,
        top=1.0 - top / height,
        wspace=wspace,
        hspace=hspace,
    )

    # labels placed from the actual axes positions
    first = axes[0, 0].get_position()
    last = axes[-1, -1].get_position()
    bottom_left = axes[-1, 0].get_position()

    for i, n in enumerate(sample_sizes):
        pos = axes[i, 0].get_position()
        fig.text(
            N_LABEL_X * sc / width,
            (pos.y0 + pos.y1) / 2,
            rf"$\mathbf{{n = {n}}}$",
            rotation=90, va="center", ha="center", fontsize=TITLE_SIZE * sc,
        )

    fig.text(
        POWER_LABEL_X * sc / width,
        (bottom_left.y0 + first.y1) / 2,
        "Power",
        rotation=90, va="center", ha="center",
        fontsize=LABEL_SIZE * sc, fontweight="bold",
    )
    fig.text(
        (bottom_left.x0 + last.x1) / 2,
        XLABEL_Y * sc / height,
        "Target censoring (%)",
        va="center", ha="center",
        fontsize=LABEL_SIZE * sc, fontweight="bold",
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    png_path = output_dir / f"{output_name}.png"
    pdf_path = output_dir / f"{output_name}.pdf"

    fig.savefig(png_path, dpi=600, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)

    print("[OK] PNG:", png_path)
    print("[OK] PDF:", pdf_path)


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--omitted-summary-csv", type=Path, default=None,
                        help="summary CSV of the omitted-covariate experiment")
    parser.add_argument("--fixed-summary-csv", type=Path, default=None,
                        help="summary CSV of the fixed-lambda experiment")
    parser.add_argument("--nph-summary-csv", type=Path, default=None,
                        help="summary CSV of the non-proportional-hazards "
                             "experiment (give at least one of the three CSVs)")
    parser.add_argument("--sample-sizes", nargs="+", type=int,
                        default=[50, 100, 500])
    parser.add_argument("--mechanism", choices=["Memoryless", "Uniform"],
                        default="Memoryless")
    parser.add_argument(
        "--fixed-lambda-label", type=str, default=None,
        help="default: read lambda_value from the fixed-lambda CSV",
    )
    parser.add_argument(
        "--nph-label", type=str, default=None,
        help="default: read gamma from the NPH CSV",
    )
    parser.add_argument("--width", type=float, default=None,
                        help="inches (default 3.25 for 2 columns, 7.0 for 3)")
    parser.add_argument("--height", type=float, default=None,
                        help="inches (default 3.0)")
    parser.add_argument("--font-scale", type=float, default=None,
                        help="default 1.0 for 2 columns, 1.25 for 3 columns")
    parser.add_argument("--wspace", type=float, default=WSPACE,
                        help="horizontal gap between panels (fraction of a panel width)")
    parser.add_argument("--hspace", type=float, default=HSPACE,
                        help="vertical gap between panels (fraction of a panel height)")
    parser.add_argument("--bands", action="store_true",
                        help="draw 95%% bands around each curve")
    parser.add_argument("--output-dir", type=Path,
                        default=Path("outputs/combined_power_figures"))
    parser.add_argument("--output-name", type=str, default=None)

    return parser.parse_args()


def main():
    args = parse_args()

    frames = []

    if args.omitted_summary_csv is not None:
        omitted_df = pd.read_csv(args.omitted_summary_csv)
        validate_summary(omitted_df, "omitted summary")
        frames.append(("Omitted covariates", omitted_df))

    if args.fixed_summary_csv is not None:
        fixed_df = pd.read_csv(args.fixed_summary_csv)
        validate_summary(fixed_df, "fixed-lambda summary")
        label = args.fixed_lambda_label
        if label is None:
            if "lambda_value" in fixed_df.columns:
                lam = float(fixed_df["lambda_value"].iloc[0])
                label = rf"Fixed $\lambda = {lam:.2f}$"
            else:
                label = r"Fixed $\lambda$"
        frames.append((label, fixed_df))

    if args.nph_summary_csv is not None:
        nph_df = pd.read_csv(args.nph_summary_csv)
        validate_summary(nph_df, "NPH summary")
        nph_label = args.nph_label
        if nph_label is None:
            if "gamma" in nph_df.columns:
                nph_label = rf"Non-PH ($\gamma = {float(nph_df['gamma'].iloc[0]):g}$)"
            else:
                nph_label = "Non-proportional hazards"
        frames.append((nph_label, nph_df))

    if not frames:
        raise SystemExit("Give at least one of --omitted-summary-csv, "
                         "--fixed-summary-csv, --nph-summary-csv.")

    three = len(frames) >= 3
    width = args.width or (7.0 if three else 3.25)
    height = args.height or 3.0
    sc = args.font_scale or (1.25 if three else 1.0)
    tags = "_".join(t for t, c in (("omitted", args.omitted_summary_csv),
                                   ("fixedlambda", args.fixed_summary_csv),
                                   ("nph", args.nph_summary_csv)) if c is not None)
    name = args.output_name or (
        f"combined_{tags}_{args.mechanism.lower()}" + ("" if three else "_1col"))

    plot_combined(
        frames=frames,
        mechanism=args.mechanism,
        sample_sizes=args.sample_sizes,
        output_dir=args.output_dir,
        output_name=name,
        width=width,
        height=height,
        bands=args.bands,
        sc=sc,
        wspace=args.wspace,
        hspace=args.hspace,
    )


if __name__ == "__main__":
    main()
