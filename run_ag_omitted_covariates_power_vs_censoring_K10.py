#!/usr/bin/env python3
"""
A vs G power as a function of censoring under a fixed omitted-covariate
misspecification.

This script RUNS THE SIMULATIONS ONLY and stores the results.

True DGP:
    4-covariate Weibull model.

Candidate model:
    lambda = 1
    shape = 1
    keeps only ONE covariate (default A)

Defaults:
    n = 50, 100, 500
    censoring = 0, 5, ..., 95%
    mechanisms = Memoryless, Uniform
    kept covariate = A
    B = 1000
    K = 10
    alpha = 0.05

Outputs:
    censoring_parameters.csv
    omitted_covariates_power_summary.csv
"""

from __future__ import annotations

import argparse
import math
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.optimize import brentq
from scipy.stats import chi2


NAMES = ("A", "B", "C", "D")
IDX = {x: i for i, x in enumerate(NAMES)}

BETA_TRUE = np.array(
    [
        math.log(2.0),
        math.log(0.5),
        math.log(2.0),
        math.log(1.5),
    ],
    dtype=float,
)

SHAPE_TRUE = 1.0


@dataclass(frozen=True)
class Config:
    mechanism: str
    q: int
    n: int


def gen_x(n, rng):
    return np.column_stack(
        [
            rng.normal(size=n),
            rng.normal(size=n),
            rng.binomial(1, 0.5, size=n),
            rng.binomial(1, 0.5, size=n),
        ]
    ).astype(float)


def sim_true(n, rng):
    x = gen_x(n, rng)
    scale = np.exp(x @ BETA_TRUE)

    u = rng.uniform(size=n)

    t = (
        scale
        * (-np.log(u)) ** (1.0 / SHAPE_TRUE)
    )

    return x, t


# ============================================================
# CENSORING CALIBRATION
# ============================================================

def calib_sample(n, seed):
    rng = np.random.default_rng(seed)
    return sim_true(n, rng)[1]


def calib_exp(t, q, rng):
    u = rng.uniform(size=t.size)
    e = -np.log1p(-u)

    def f(rate):
        return float(
            np.mean(e / rate < t)
            - q
        )

    lo, hi = 1e-10, 1.0

    while f(hi) < 0:
        hi *= 2.0

    return float(
        brentq(
            f,
            lo,
            hi,
            xtol=1e-12,
            rtol=1e-10,
        )
    )


def calib_unif(t, q, rng):
    u = rng.uniform(size=t.size)

    def f(b):
        return float(
            np.mean(b * u < t)
            - q
        )

    lo = 1e-12
    hi = max(
        1.0,
        float(np.quantile(t, 0.99)),
    )

    while f(hi) > 0:
        hi *= 2.0

    return float(
        brentq(
            f,
            lo,
            hi,
            xtol=1e-12,
            rtol=1e-10,
        )
    )


def calibrate_table(
    qs,
    mechs,
    ncal,
    seed,
):
    t = calib_sample(
        ncal,
        seed + 99173,
    )

    rows = []

    for mi, m in enumerate(mechs):
        for qi, q in enumerate(qs):

            if q == 0:
                continue

            rng = np.random.default_rng(
                np.random.SeedSequence(
                    [
                        seed,
                        8801,
                        mi,
                        qi,
                        q,
                    ]
                )
            )

            if m == "Memoryless":
                value = calib_exp(
                    t,
                    q / 100.0,
                    rng,
                )
                pname = "rate"

            else:
                value = calib_unif(
                    t,
                    q / 100.0,
                    rng,
                )
                pname = "upper"

            rows.append(
                {
                    "mechanism": m,
                    "target_censoring_percent": q,
                    "parameter_name": pname,
                    "parameter_value": value,
                    "calibration_sample_size": ncal,
                }
            )

    return pd.DataFrame(rows)


def censor_times(
    n,
    mechanism,
    q,
    param,
    rng,
):
    if q == 0:
        return np.full(
            n,
            np.inf,
            dtype=float,
        )

    if mechanism == "Memoryless":
        return rng.exponential(
            1.0 / param,
            size=n,
        )

    return rng.uniform(
        0.0,
        param,
        size=n,
    )


# ============================================================
# OMITTED-COVARIATE CANDIDATE
# ============================================================

def candidate_u_one_cov(
    y,
    x,
    kept,
):
    """
    Correct shape and lambda=1, but only one covariate is retained
    in the candidate linear predictor.
    """
    j = IDX[kept]

    eta = (
        x[:, j]
        * BETA_TRUE[j]
    )

    scale = np.exp(eta)

    s = np.exp(
        -np.maximum(
            y / scale,
            0.0,
        ) ** SHAPE_TRUE
    )

    return np.clip(
        1.0 - s,
        0.0,
        1.0,
    )


# ============================================================
# A-CALIBRATION COUNTS
# ============================================================

def counts(u, status, K):
    a = min(
        0.999,
        float(np.max(u)),
    )

    if (
        not np.isfinite(a)
        or a <= 0.0
    ):
        raise ValueError("bad a")

    edges = np.linspace(
        0.0,
        a,
        K + 1,
    )

    # Strict upper endpoint in every bin,
    # matching the corrected R implementation.
    N = np.zeros(
        K,
        dtype=float,
    )

    event_mask = (
        status == 1
    )

    for k in range(K):
        lo = float(edges[k])
        hi = float(edges[k + 1])

        N[k] = np.sum(
            event_mask
            & (u >= lo)
            & (u < hi)
        )

    E = np.zeros(
        K,
        dtype=float,
    )

    for k in range(K):
        lo = float(edges[k])
        hi = float(edges[k + 1])

        z = u[
            u > lo
        ]

        if z.size == 0:
            continue

        upper = np.minimum(
            z,
            hi,
        )

        upper = upper[
            upper > lo
        ]

        if upper.size:
            E[k] = np.log(
                (1.0 - lo)
                / (1.0 - upper)
            ).sum()

    return N, E


def stat_a(N, E):
    if (
        np.any(~np.isfinite(E))
        or np.any(E <= 0.0)
    ):
        return np.nan

    return float(
        np.sum(
            (N - E) ** 2
            / E
        )
    )


def stat_g(N, E):
    if (
        np.any(~np.isfinite(E))
        or np.any(E <= 0.0)
    ):
        return np.nan

    term = np.empty_like(E)

    zero = (
        N == 0.0
    )

    term[zero] = E[zero]

    nonzero = ~zero

    term[nonzero] = (
        N[nonzero]
        * np.log(
            N[nonzero]
            / E[nonzero]
        )
        - N[nonzero]
        + E[nonzero]
    )

    value = float(
        2.0
        * np.sum(term)
    )

    if -1e-10 < value < 0.0:
        return 0.0

    return value


# ============================================================
# MONTE CARLO
# ============================================================

def seed_for(
    base,
    mechanism,
    q,
    n,
    kept,
):
    mechanism_code = (
        1
        if mechanism == "Memoryless"
        else 2
    )

    return np.random.SeedSequence(
        [
            base,
            mechanism_code,
            q,
            n,
            IDX[kept] + 1,
        ]
    )


def run_cfg(
    cfg,
    param,
    B,
    K,
    alpha,
    base,
    kept,
):
    rng = np.random.default_rng(
        seed_for(
            base,
            cfg.mechanism,
            cfg.q,
            cfg.n,
            kept,
        )
    )

    crit = float(
        chi2.ppf(
            1.0 - alpha,
            df=K,
        )
    )

    rej = {
        "A": 0,
        "G": 0,
    }

    valid = {
        "A": 0,
        "G": 0,
    }

    sums = {
        "A": 0.0,
        "G": 0.0,
    }

    cens_sum = 0.0
    event_sum = 0.0

    ntot = 0.0
    etot = 0.0
    cnt = 0

    for _ in range(B):

        x, t = sim_true(
            cfg.n,
            rng,
        )

        c = censor_times(
            cfg.n,
            cfg.mechanism,
            cfg.q,
            param,
            rng,
        )

        y = np.minimum(
            t,
            c,
        )

        status = (
            t <= c
        ).astype(int)

        cens_sum += (
            1.0
            - float(np.mean(status))
        )

        event_sum += float(
            np.sum(status)
        )

        u = candidate_u_one_cov(
            y,
            x,
            kept,
        )

        try:
            N, E = counts(
                u,
                status,
                K,
            )

        except Exception:
            continue

        if (
            np.all(np.isfinite(E))
            and np.all(E > 0.0)
        ):
            ntot += float(
                np.sum(N)
            )

            etot += float(
                np.sum(E)
            )

            cnt += 1

        vals = {
            "A": stat_a(N, E),
            "G": stat_g(N, E),
        }

        for method, value in vals.items():

            if np.isfinite(value):
                valid[method] += 1
                sums[method] += value
                rej[method] += int(
                    value > crit
                )

    rows = []

    for method in ("A", "G"):

        v = valid[method]

        p = (
            rej[method] / v
            if v
            else np.nan
        )

        rows.append(
            {
                "mechanism":
                    cfg.mechanism,

                "n":
                    cfg.n,

                "target_censoring_percent":
                    cfg.q,

                "lambda_value":
                    1.0,

                "misspecification":
                    "omitted_covariates",

                "kept_covariate":
                    kept,

                "omitted_covariates":
                    ",".join(
                        z
                        for z in NAMES
                        if z != kept
                    ),

                "method":
                    method,

                "df":
                    K,

                "alpha":
                    alpha,

                "theoretical_critical":
                    crit,

                "rejection_count":
                    rej[method],

                "valid_repetitions":
                    v,

                "requested_repetitions":
                    B,

                "rejection_probability":
                    p,

                "mcse":
                    (
                        math.sqrt(
                            p
                            * (1.0 - p)
                            / v
                        )
                        if v
                        else np.nan
                    ),

                "mean_statistic":
                    (
                        sums[method] / v
                        if v
                        else np.nan
                    ),

                "mean_realized_censoring":
                    cens_sum / B,

                "mean_event_count":
                    event_sum / B,

                "mean_observed_total":
                    (
                        ntot / cnt
                        if cnt
                        else np.nan
                    ),

                "mean_expected_total":
                    (
                        etot / cnt
                        if cnt
                        else np.nan
                    ),
            }
        )

    return pd.DataFrame(rows)


# ============================================================
# CLI
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser()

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
        "--censoring-rates",
        nargs="+",
        type=int,
        default=list(
            range(
                0,
                100,
                5,
            )
        ),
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
        "--kept-covariate",
        choices=list(NAMES),
        default="A",
    )

    parser.add_argument(
        "--repetitions",
        type=int,
        default=1000,
    )

    parser.add_argument(
        "--n-intervals",
        type=int,
        default=10,
    )

    parser.add_argument(
        "--alpha",
        type=float,
        default=0.05,
    )

    parser.add_argument(
        "--jobs",
        type=int,
        default=32,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=20260924,
    )

    parser.add_argument(
        "--calibration-n",
        type=int,
        default=100000,
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            "outputs/"
            "ag_omitted_covariates_power_vs_censoring_K10"
        ),
    )

    parser.add_argument(
        "--reuse-censoring-parameters",
        type=Path,
        default=None,
    )

    return parser.parse_args()


def main():
    args = parse_args()

    if args.n_intervals != 10:
        raise ValueError(
            "This experiment is fixed to K=10."
        )

    for q in args.censoring_rates:
        if q < 0 or q >= 100:
            raise ValueError(
                "Need 0 <= q < 100."
            )

    for var in [
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ]:
        os.environ.setdefault(
            var,
            "1",
        )

    out = (
        args.output_dir
        .resolve()
    )

    out.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # Censoring parameters
    # --------------------------------------------------------

    if args.reuse_censoring_parameters:

        tab = pd.read_csv(
            args.reuse_censoring_parameters
        )

    else:

        print(
            "[INFO] Calibrating censoring parameters..."
        )

        tab = calibrate_table(
            args.censoring_rates,
            args.mechanisms,
            args.calibration_n,
            args.seed,
        )

    censoring_csv = (
        out
        / "censoring_parameters.csv"
    )

    tab.to_csv(
        censoring_csv,
        index=False,
    )

    print(
        "[INFO] Censoring parameters:",
        censoring_csv,
    )

    lookup = {
        (
            row.mechanism,
            int(
                row.target_censoring_percent
            ),
        ):
        float(
            row.parameter_value
        )

        for row
        in tab.itertuples(
            index=False
        )
    }

    # --------------------------------------------------------
    # Configurations
    # --------------------------------------------------------

    cfgs = [
        Config(
            mechanism,
            q,
            n,
        )

        for mechanism
        in args.mechanisms

        for q
        in args.censoring_rates

        for n
        in args.sample_sizes
    ]

    print(
        "[INFO] Configurations:",
        len(cfgs),
    )

    print(
        "[INFO] Repetitions/configuration:",
        args.repetitions,
    )

    # --------------------------------------------------------
    # Monte Carlo
    # --------------------------------------------------------

    results = Parallel(
        n_jobs=args.jobs,
        backend="loky",
        verbose=10,
    )(
        delayed(
            run_cfg
        )(
            cfg,
            (
                None
                if cfg.q == 0
                else lookup[
                    (
                        cfg.mechanism,
                        cfg.q,
                    )
                ]
            ),
            args.repetitions,
            args.n_intervals,
            args.alpha,
            args.seed,
            args.kept_covariate,
        )

        for cfg
        in cfgs
    )

    df = pd.concat(
        results,
        ignore_index=True,
    )

    summary_csv = (
        out
        / "omitted_covariates_power_summary.csv"
    )

    df.to_csv(
        summary_csv,
        index=False,
    )

    print(
        "[INFO] Summary:",
        summary_csv,
    )

    print("[DONE]")


if __name__ == "__main__":
    main()
