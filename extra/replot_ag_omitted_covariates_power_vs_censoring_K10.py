#!/usr/bin/env python3
"""
Paper-ready plotting script for the omitted-covariate
power-vs-censoring experiment.

This script DOES NOT rerun simulations.
It only reads omitted_covariates_power_summary.csv and regenerates figures.

Design:
    n = 50, 100, 500
    one 1x3 figure per censoring mechanism
    A-calibration: dashed
    G-calibration: solid
    legend only in first subplot, upper-left
    no internal figure title
    no explanatory text under the panels
    bold titles, tick labels and common axis labels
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


def make_ticks_bold(ax):
    for label in ax.get_xticklabels():
        label.set_fontweight("bold")

    for label in ax.get_yticklabels():
        label.set_fontweight("bold")


def plot_grid(
    df,
    mechanism,
    sample_sizes,
    alpha,
    output_dir,
):
    data = df.loc[
        df["mechanism"]
        == mechanism
    ].copy()

    fig, axes = plt.subplots(
        1,
        len(sample_sizes),
        figsize=(7.1, 2.55),
        sharex=True,
        sharey=True,
    )

    axes = np.atleast_1d(
        axes
    )

    color_a = "#0072B2"
    color_g = "#D55E00"

    for j, n in enumerate(sample_sizes):

        ax = axes[j]

        panel = data.loc[
            data["n"] == n
        ]

        # ----------------------------------------------------
        # A-calibration: dashed
        # ----------------------------------------------------

        a_data = panel.loc[
            panel["method"] == "A"
        ].sort_values(
            "target_censoring_percent"
        )

        ax.plot(
            a_data[
                "target_censoring_percent"
            ],
            a_data[
                "rejection_probability"
            ],
            color=color_a,
            linestyle="--",
            linewidth=1.65,
            label="A-calibration",
        )

        # ----------------------------------------------------
        # G-calibration: solid
        # ----------------------------------------------------

        g_data = panel.loc[
            panel["method"] == "G"
        ].sort_values(
            "target_censoring_percent"
        )

        ax.plot(
            g_data[
                "target_censoring_percent"
            ],
            g_data[
                "rejection_probability"
            ],
            color=color_g,
            linestyle="-",
            linewidth=1.75,
            label="G-calibration",
        )

        # ----------------------------------------------------
        # Nominal alpha
        # ----------------------------------------------------

        ax.axhline(
            alpha,
            color="0.45",
            linestyle=":",
            linewidth=0.8,
            zorder=0,
        )

        # ----------------------------------------------------
        # Axes
        # ----------------------------------------------------

        ax.set_xlim(
            -1,
            96,
        )

        ax.set_ylim(
            0.0,
            1.0,
        )

        ax.set_xticks(
            [
                0,
                20,
                40,
                60,
                80,
            ]
        )

        ax.set_yticks(
            [
                0.0,
                0.25,
                0.50,
                0.75,
                1.0,
            ]
        )

        ax.yaxis.set_major_formatter(
            PercentFormatter(
                xmax=1.0,
                decimals=0,
            )
        )

        ax.tick_params(
            axis="both",
            labelsize=7,
            length=2.5,
            pad=2,
        )

        make_ticks_bold(
            ax
        )

        ax.grid(
            axis="y",
            alpha=0.14,
            linewidth=0.5,
        )

        # ----------------------------------------------------
        # Column title
        # ----------------------------------------------------

        ax.set_title(
            rf"$\mathbf{{n = {n}}}$",
            fontsize=9,
            pad=3,
        )

        # ----------------------------------------------------
        # Legend ONLY in first panel
        # ----------------------------------------------------

        if j == 0:
            ax.legend(
                loc="upper right",
                frameon=False,
                fontsize=6.6,
                handlelength=2.3,
                handletextpad=0.45,
                borderaxespad=0.35,
                labelspacing=0.20,
                prop={
                    "size": 6.6,
                    "weight": "bold",
                },
            )

    # ========================================================
    # Common labels
    # ========================================================

    fig.supxlabel(
        "Target censoring (%)",
        fontsize=9,
        fontweight="bold",
        y=0.035,
    )

    fig.supylabel(
        "Power",
        fontsize=9,
        fontweight="bold",
        x=0.018,
    )

    # ========================================================
    # Compact AISTATS layout
    # ========================================================

    fig.subplots_adjust(
        left=0.085,
        right=0.995,
        bottom=0.20,
        top=0.90,
        wspace=0.10,
    )

    # ========================================================
    # Save
    # ========================================================

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    kept = str(
        data[
            "kept_covariate"
        ].iloc[0]
    )

    stem = (
        f"power_vs_censoring_"
        f"{mechanism}_"
        f"keep_{kept}_K10_paper"
    )

    png_path = (
        output_dir
        / f"{stem}.png"
    )

    pdf_path = (
        output_dir
        / f"{stem}.pdf"
    )

    fig.savefig(
        png_path,
        dpi=600,
        bbox_inches="tight",
        pad_inches=0.02,
    )

    fig.savefig(
        pdf_path,
        bbox_inches="tight",
        pad_inches=0.02,
    )

    plt.close(fig)

    print(
        "[OK] PNG:",
        png_path,
    )

    print(
        "[OK] PDF:",
        pdf_path,
    )


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--summary-csv",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--sample-sizes",
        nargs="+",
        type=int,
        default=[
            50,
            100,
            500,
        ],
    )

    parser.add_argument(
        "--mechanisms",
        nargs="+",
        choices=[
            "Memoryless",
            "Uniform",
        ],
        default=[
            "Memoryless",
            "Uniform",
        ],
    )

    parser.add_argument(
        "--alpha",
        type=float,
        default=0.05,
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            "outputs/"
            "ag_omitted_covariates_power_vs_censoring_K10/"
            "paper_figures"
        ),
    )

    return parser.parse_args()


def main():
    args = parse_args()

    df = pd.read_csv(
        args.summary_csv
    )

    required = {
        "mechanism",
        "n",
        "target_censoring_percent",
        "kept_covariate",
        "method",
        "rejection_probability",
    }

    missing = (
        required
        - set(df.columns)
    )

    if missing:
        raise ValueError(
            "Missing columns: "
            f"{sorted(missing)}"
        )

    for mechanism in args.mechanisms:

        plot_grid(
            df=df,
            mechanism=mechanism,
            sample_sizes=args.sample_sizes,
            alpha=args.alpha,
            output_dir=args.output_dir,
        )


if __name__ == "__main__":
    main()
