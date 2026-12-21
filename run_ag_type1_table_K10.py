#!/usr/bin/env python3
"""
Type-I error experiment for A-calibration and G-calibration at lambda = 1.

Defaults:
  n = 50, 100, 500, 1000
  censoring = 20%, 50%, 80%
  mechanism = Memoryless
  repetitions = 10000
  K = 10
  alpha = 0.05

Outputs:
  censoring_parameters.csv
  type1_summary_long.csv
  type1_table_memoryless.csv
  type1_table_memoryless_numeric.csv
"""

from __future__ import annotations

import argparse
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.optimize import brentq
from scipy.stats import chi2


BETA_TRUE = np.array(
    [math.log(2.0), math.log(0.5), math.log(2.0), math.log(1.5)],
    dtype=float,
)
SHAPE_TRUE = 1.0


@dataclass(frozen=True)
class Config:
    mechanism: str
    q_percent: int
    n: int


def generate_covariates(n: int, rng: np.random.Generator) -> np.ndarray:
    a = rng.normal(0.0, 1.0, size=n)
    b = rng.normal(0.0, 1.0, size=n)
    c = rng.binomial(1, 0.5, size=n)
    d = rng.binomial(1, 0.5, size=n)
    return np.column_stack([a, b, c, d]).astype(float)


def simulate_true_survival(
    n: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    x = generate_covariates(n, rng)
    scale = np.exp(x @ BETA_TRUE)
    u = rng.uniform(0.0, 1.0, size=n)
    t = scale * (-np.log(u)) ** (1.0 / SHAPE_TRUE)
    return x, t


def calibration_survival_sample(
    n_calibration: int,
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    _, t = simulate_true_survival(n_calibration, rng)
    return t


def calibrate_memoryless_rate(
    t_cal: np.ndarray,
    q: float,
    rng: np.random.Generator,
) -> float:
    u = rng.uniform(0.0, 1.0, size=t_cal.size)
    exp_unit = -np.log1p(-u)

    def f(rate: float) -> float:
        c = exp_unit / rate
        return float(np.mean(c < t_cal) - q)

    lo, hi = 1e-10, 1.0
    while f(hi) < 0.0:
        hi *= 2.0
        if hi > 1e10:
            raise RuntimeError("Could not bracket exponential censoring rate.")

    return float(brentq(f, lo, hi, xtol=1e-12, rtol=1e-10, maxiter=200))


def calibrate_uniform_upper(
    t_cal: np.ndarray,
    q: float,
    rng: np.random.Generator,
) -> float:
    u = rng.uniform(0.0, 1.0, size=t_cal.size)

    def f(upper: float) -> float:
        c = upper * u
        return float(np.mean(c < t_cal) - q)

    lo = 1e-12
    hi = max(1.0, float(np.quantile(t_cal, 0.99)))
    while f(hi) > 0.0:
        hi *= 2.0
        if hi > 1e12:
            raise RuntimeError("Could not bracket uniform censoring upper bound.")

    return float(brentq(f, lo, hi, xtol=1e-12, rtol=1e-10, maxiter=200))


def calibrate_all_censoring_parameters(
    censoring_rates: Iterable[int],
    mechanisms: Iterable[str],
    n_calibration: int,
    base_seed: int,
) -> pd.DataFrame:
    t_cal = calibration_survival_sample(
        n_calibration=n_calibration,
        seed=base_seed + 99173,
    )

    rows: List[dict] = []

    for mech_idx, mechanism in enumerate(mechanisms):
        for q_idx, q_percent in enumerate(censoring_rates):
            q = q_percent / 100.0
            rng = np.random.default_rng(
                np.random.SeedSequence(
                    [base_seed, 8801, mech_idx, q_idx, q_percent]
                )
            )

            if mechanism == "Memoryless":
                parameter = calibrate_memoryless_rate(t_cal, q, rng)
                parameter_name = "rate"
            elif mechanism == "Uniform":
                parameter = calibrate_uniform_upper(t_cal, q, rng)
                parameter_name = "upper"
            else:
                raise ValueError(f"Unknown mechanism: {mechanism}")

            rows.append(
                {
                    "mechanism": mechanism,
                    "target_censoring_percent": int(q_percent),
                    "parameter_name": parameter_name,
                    "parameter_value": parameter,
                    "calibration_sample_size": int(n_calibration),
                }
            )

    return pd.DataFrame(rows)


def generate_censoring_times(
    n: int,
    mechanism: str,
    parameter: float,
    rng: np.random.Generator,
) -> np.ndarray:
    if mechanism == "Memoryless":
        return rng.exponential(scale=1.0 / parameter, size=n)
    if mechanism == "Uniform":
        return rng.uniform(0.0, parameter, size=n)
    raise ValueError(f"Unknown mechanism: {mechanism}")


def candidate_u_null(
    observed_time: np.ndarray,
    x: np.ndarray,
) -> np.ndarray:
    # lambda = 1: candidate is exactly the true model.
    scale = np.exp(x @ BETA_TRUE)
    z = np.maximum(observed_time / scale, 0.0)
    survival = np.exp(-np.power(z, SHAPE_TRUE))
    return np.clip(1.0 - survival, 0.0, 1.0)


def a_calibration_counts(
    u: np.ndarray,
    status: np.ndarray,
    k_intervals: int,
) -> Tuple[np.ndarray, np.ndarray]:
    # Same corrected implementation as our other experiments:
    # a = min(0.999, max(U)), strict upper endpoint in every bin.
    u = np.asarray(u, dtype=float)
    status = np.asarray(status, dtype=int)

    a = min(0.999, float(np.max(u)))
    if not np.isfinite(a) or a <= 0.0:
        raise ValueError("Invalid A-calibration endpoint.")

    edges = np.linspace(0.0, a, k_intervals + 1)

    observed = np.zeros(k_intervals, dtype=float)
    event_mask = status == 1

    for k in range(k_intervals):
        lo = float(edges[k])
        hi = float(edges[k + 1])
        observed[k] = np.sum(
            event_mask
            & (u >= lo)
            & (u < hi)
        )

    expected = np.zeros(k_intervals, dtype=float)

    for k in range(k_intervals):
        lo = float(edges[k])
        hi = float(edges[k + 1])

        z = u[u > lo]
        if z.size == 0:
            continue

        upper = np.minimum(z, hi)
        upper = upper[upper > lo]

        if upper.size == 0:
            continue

        expected[k] = np.log(
            (1.0 - lo) / (1.0 - upper)
        ).sum()

    return observed, expected


def a_statistic(
    observed: np.ndarray,
    expected: np.ndarray,
) -> float:
    if np.any(~np.isfinite(expected)) or np.any(expected <= 0.0):
        return float("nan")
    return float(np.sum((observed - expected) ** 2 / expected))


def g_statistic(
    observed: np.ndarray,
    expected: np.ndarray,
) -> float:
    if np.any(~np.isfinite(expected)) or np.any(expected <= 0.0):
        return float("nan")

    observed = np.asarray(observed, dtype=float)
    expected = np.asarray(expected, dtype=float)

    term = np.empty_like(expected)

    zero = observed == 0.0
    term[zero] = expected[zero]

    nonzero = ~zero
    term[nonzero] = (
        observed[nonzero] * np.log(observed[nonzero] / expected[nonzero])
        - observed[nonzero]
        + expected[nonzero]
    )

    value = float(2.0 * np.sum(term))
    return 0.0 if -1e-10 < value < 0.0 else value


def config_seed(
    base_seed: int,
    mechanism: str,
    q_percent: int,
    n: int,
) -> np.random.SeedSequence:
    mechanism_code = 1 if mechanism == "Memoryless" else 2
    return np.random.SeedSequence(
        [base_seed, mechanism_code, q_percent, n, 10001]
    )


def run_configuration(
    config: Config,
    censor_param: float,
    repetitions: int,
    k_intervals: int,
    alpha: float,
    base_seed: int,
) -> pd.DataFrame:
    rng = np.random.default_rng(
        config_seed(
            base_seed,
            config.mechanism,
            config.q_percent,
            config.n,
        )
    )

    critical = float(
        chi2.ppf(1.0 - alpha, df=k_intervals)
    )

    rejection_count = {"A": 0, "G": 0}
    valid_count = {"A": 0, "G": 0}
    statistic_sum = {"A": 0.0, "G": 0.0}

    censoring_sum = 0.0
    event_count_sum = 0.0

    for _ in range(repetitions):
        x, true_t = simulate_true_survival(config.n, rng)

        censor_t = generate_censoring_times(
            n=config.n,
            mechanism=config.mechanism,
            parameter=censor_param,
            rng=rng,
        )

        observed_time = np.minimum(true_t, censor_t)
        status = (true_t <= censor_t).astype(int)

        censoring_sum += 1.0 - float(np.mean(status))
        event_count_sum += float(np.sum(status))

        u = candidate_u_null(observed_time, x)

        try:
            observed, expected = a_calibration_counts(
                u,
                status,
                k_intervals,
            )
        except Exception:
            continue

        values = {
            "A": a_statistic(observed, expected),
            "G": g_statistic(observed, expected),
        }

        for method, value in values.items():
            if np.isfinite(value):
                valid_count[method] += 1
                statistic_sum[method] += value
                rejection_count[method] += int(value > critical)

    rows: List[dict] = []

    for method in ("A", "G"):
        valid = int(valid_count[method])
        rejects = int(rejection_count[method])

        if valid > 0:
            phat = rejects / valid
            mcse = math.sqrt(phat * (1.0 - phat) / valid)
            mean_statistic = statistic_sum[method] / valid
        else:
            phat = float("nan")
            mcse = float("nan")
            mean_statistic = float("nan")

        rows.append(
            {
                "mechanism": config.mechanism,
                "n": config.n,
                "target_censoring_percent": config.q_percent,
                "q": config.q_percent / 100.0,
                "lambda": 1.0,
                "method": method,
                "alpha": alpha,
                "K": k_intervals,
                "theoretical_critical": critical,
                "rejection_count": rejects,
                "valid_repetitions": valid,
                "requested_repetitions": repetitions,
                "rejection_probability": phat,
                "mcse": mcse,
                "mean_statistic": mean_statistic,
                "mean_realized_censoring": censoring_sum / repetitions,
                "mean_event_count": event_count_sum / repetitions,
            }
        )

    return pd.DataFrame(rows)


def build_paper_tables(
    summary: pd.DataFrame,
    sample_sizes: List[int],
    censoring_rates: List[int],
    mechanism: str,
    decimals: int,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    d = summary.loc[
        summary["mechanism"] == mechanism
    ].copy()

    formatted_rows = []
    numeric_rows = []

    for n in sample_sizes:
        formatted_row = {"n": n}
        numeric_row = {"n": n}

        for q_percent in censoring_rates:
            panel = d.loc[
                (d["n"] == n)
                & (d["target_censoring_percent"] == q_percent)
            ]

            a_row = panel.loc[panel["method"] == "A"]
            g_row = panel.loc[panel["method"] == "G"]

            a = (
                float(a_row["rejection_probability"].iloc[0])
                if not a_row.empty
                else float("nan")
            )

            g = (
                float(g_row["rejection_probability"].iloc[0])
                if not g_row.empty
                else float("nan")
            )

            q_label = f"q = {q_percent / 100.0:.2f}"

            formatted_row[q_label] = (
                f"{a:.{decimals}f} / {g:.{decimals}f}"
            )

            numeric_row[f"A_q{q_percent}"] = a
            numeric_row[f"G_q{q_percent}"] = g

        formatted_rows.append(formatted_row)
        numeric_rows.append(numeric_row)

    return (
        pd.DataFrame(formatted_rows),
        pd.DataFrame(numeric_rows),
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--sample-sizes",
        nargs="+",
        type=int,
        default=[50, 100, 500, 1000],
    )

    parser.add_argument(
        "--censoring-rates",
        nargs="+",
        type=int,
        default=[20, 50, 80],
    )

    parser.add_argument(
        "--mechanisms",
        nargs="+",
        choices=["Memoryless", "Uniform"],
        default=["Memoryless"],
    )

    parser.add_argument(
        "--repetitions",
        type=int,
        default=10000,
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
        default=20261001,
    )

    parser.add_argument(
        "--calibration-n",
        type=int,
        default=100000,
    )

    parser.add_argument(
        "--table-decimals",
        type=int,
        default=3,
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/ag_type1_table_K10"),
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.n_intervals != 10:
        raise ValueError("This experiment is fixed to K=10.")

    for q in args.censoring_rates:
        if q <= 0 or q >= 100:
            raise ValueError("For this table use 0 < q < 100.")

    for variable in [
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ]:
        os.environ.setdefault(variable, "1")

    outdir = args.output_dir.resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    print("[INFO] Calibrating censoring parameters...")

    censoring_parameters = calibrate_all_censoring_parameters(
        censoring_rates=args.censoring_rates,
        mechanisms=args.mechanisms,
        n_calibration=args.calibration_n,
        base_seed=args.seed,
    )

    censoring_path = outdir / "censoring_parameters.csv"
    censoring_parameters.to_csv(censoring_path, index=False)

    lookup: Dict[Tuple[str, int], float] = {
        (
            str(row.mechanism),
            int(row.target_censoring_percent),
        ): float(row.parameter_value)
        for row in censoring_parameters.itertuples(index=False)
    }

    configs = [
        Config(
            mechanism=mechanism,
            q_percent=q,
            n=n,
        )
        for mechanism in args.mechanisms
        for q in args.censoring_rates
        for n in args.sample_sizes
    ]

    print("[INFO] Configurations:", len(configs))
    print("[INFO] Repetitions/configuration:", args.repetitions)

    results = Parallel(
        n_jobs=args.jobs,
        backend="loky",
        verbose=10,
    )(
        delayed(run_configuration)(
            config=config,
            censor_param=lookup[
                (config.mechanism, config.q_percent)
            ],
            repetitions=args.repetitions,
            k_intervals=args.n_intervals,
            alpha=args.alpha,
            base_seed=args.seed,
        )
        for config in configs
    )

    summary = pd.concat(results, ignore_index=True)

    long_path = outdir / "type1_summary_long.csv"
    summary.to_csv(long_path, index=False)

    print("[INFO] Long summary:", long_path)

    for mechanism in args.mechanisms:
        formatted, numeric = build_paper_tables(
            summary=summary,
            sample_sizes=args.sample_sizes,
            censoring_rates=args.censoring_rates,
            mechanism=mechanism,
            decimals=args.table_decimals,
        )

        mech_tag = mechanism.lower()

        formatted_path = (
            outdir
            / f"type1_table_{mech_tag}.csv"
        )

        numeric_path = (
            outdir
            / f"type1_table_{mech_tag}_numeric.csv"
        )

        formatted.to_csv(
            formatted_path,
            index=False,
        )

        numeric.to_csv(
            numeric_path,
            index=False,
        )

        print("[INFO] Paper table:", formatted_path)
        print("[INFO] Numeric table:", numeric_path)
        print()
        print(f"[TABLE PREVIEW: {mechanism}]")
        print(formatted.to_string(index=False))
        print()

    print("[DONE]")


if __name__ == "__main__":
    main()
