#!/usr/bin/env python3
"""
Non-proportional-hazards misspecification with a FIXED fitted PH model.

  1. Data are generated from a non-proportional-hazards model (time-varying
     effect of X3, strength gamma):
         h(t | x) = exp(-x' beta0) * t^(gamma * x3)
         S(t | x) = exp(-exp(-x' beta0) t^s / s),   s = 1 + gamma * x3
     (time-varying effect of X3; gamma = 0 would be proportional hazards).
  2. A PROPORTIONAL-hazards model is fitted ONCE, on a large UNCENSORED sample
     (n_train = 20000) from this model: Weibull PH with a common shape,
         S_hat(t | x) = exp(-(t exp(-eta))^rho),  eta = b0 + x' beta,
     by maximum likelihood. Its parameters are then frozen: the fitted model is
     the same in every replicate, sample size and censoring level, so
     differences between A and G cannot come from estimation or from the
     censoring of a training set.
  3. For every (mechanism, censoring rate q, n), M replicates of a test sample
     of size n are drawn from the NPH model, censored independently, and
     A- and G-calibration are applied to the frozen PH model on the same counts.

The fitted PH model is misspecified by construction (the data are not
proportional-hazards), and the truth is known: rejection rates are powers
against this misspecification (there is no null value to calibrate the level).
The A and G counts/statistics are copied verbatim from the other simulation
scripts; the Weibull fit is imported from run_real_data_calibration.py, which
must be in the same folder.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
os.environ["PYTHONPATH"] = _HERE + os.pathsep + os.environ.get("PYTHONPATH", "")

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.optimize import brentq
from scipy.stats import chi2

import run_real_data_calibration as base


# ------------------------------------------------------------------
# Data-generating model, censoring, and A/G counts and statistics
# (copied verbatim from the other simulation scripts)
# ------------------------------------------------------------------

BETA0 = np.array([math.log(2.0), math.log(0.5), math.log(2.0), math.log(1.5)])
Z95 = 1.959963984540054


def a_calibration_counts(
    u: np.ndarray,
    status: np.ndarray,
    k_intervals: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    a = min(0.999, max(U))
    K equal bins on [0,a].

    N_k = sum delta_i 1(U_i in I_k)

    E_k = n int_{I_k} (1-Hhat(v))/(1-v) dv.

    The empirical-CDF integral is evaluated exactly via
      n(1-Hhat(v)) = sum_i 1(U_i > v).
    """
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

        mask = u > lo
        if not np.any(mask):
            continue

        upper = np.minimum(u[mask], hi)
        upper = upper[upper > lo]
        if upper.size == 0:
            continue

        expected[k] = np.log(
            (1.0 - lo) / (1.0 - upper)
        ).sum()

    return observed, expected, edges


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
    """
    Complete count deviance:
      2 sum [N log(N/E) - N + E]
    with 0 log(0/E)=0.
    """
    if np.any(~np.isfinite(expected)) or np.any(expected <= 0.0):
        return float("nan")

    observed = np.asarray(observed, dtype=float)
    expected = np.asarray(expected, dtype=float)

    term = np.empty_like(expected)

    zero = observed == 0.0
    term[zero] = expected[zero]

    nz = ~zero
    term[nz] = (
        observed[nz] * np.log(observed[nz] / expected[nz])
        - observed[nz]
        + expected[nz]
    )

    value = float(2.0 * np.sum(term))

    if -1e-10 < value < 0.0:
        value = 0.0

    return value


def wilson(k, v):
    if v == 0:
        return float("nan"), float("nan")
    p = k / v
    z2 = Z95 ** 2
    d = 1.0 + z2 / v
    c = (p + z2 / (2.0 * v)) / d
    h = Z95 * math.sqrt(p * (1.0 - p) / v + z2 / (4.0 * v * v)) / d
    return c - h, c + h


def gen_x(n, rng):
    return np.column_stack([rng.normal(size=n), rng.normal(size=n),
                            rng.binomial(1, 0.5, size=n),
                            rng.binomial(1, 0.5, size=n)]).astype(float)


def event_times(x, e, gamma):
    s = 1.0 + gamma * x[:, 2]
    return (s * np.exp(x @ BETA0) * e) ** (1.0 / s)


def calibrate(mechanism, t, q, u_unit):
    if mechanism == "Memoryless":
        e = -np.log1p(-u_unit)
        f = lambda rate: float(np.mean(e / rate < t) - q)
        lo, hi = 1e-16, 1.0
        while f(hi) < 0:
            hi *= 2.0
        return float(brentq(f, lo, hi, xtol=1e-18, rtol=1e-10))
    f = lambda b: float(np.mean(b * u_unit < t) - q)
    lo, hi = 1e-12, max(1.0, float(np.quantile(t, 0.99)))
    while f(hi) > 0:
        hi *= 2.0
    return float(brentq(f, lo, hi, xtol=1e-12, rtol=1e-10))


def censor(mechanism, u, param):
    return -np.log1p(-u) / param if mechanism == "Memoryless" else u * param




def fit_ph_model(gamma, n_train, seed):
    """Weibull PH fitted on an uncensored NPH sample; returns frozen parameters."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, 777]))
    x = gen_x(n_train, rng)
    t = event_times(x, rng.exponential(size=n_train), gamma)
    res = base.fit_weibull(x, np.maximum(t, 1e-12), np.ones(n_train), 0.0)
    if not np.all(np.isfinite(res.x)):
        raise RuntimeError("PH fit returned non-finite parameters.")
    return res.x, bool(res.success)


def candidate_u(y, x, theta):
    s = base.weibull_survival(theta, x, y)
    return np.clip(1.0 - s, 0.0, 1.0)


def run_config(mech, q, n, params, theta, gamma, M, K, alpha, seed):
    rng = np.random.default_rng(
        np.random.SeedSequence([seed, 1 if mech == "Memoryless" else 2, q, n]))
    crit = float(chi2.ppf(1.0 - alpha, df=K))
    rej = {"A": 0, "G": 0}
    val = {"A": 0, "G": 0}
    ssum = {"A": 0.0, "G": 0.0}
    both = only_a = only_g = pair = 0
    cens = events = min_e = empty = 0.0
    nobs = nexp = 0.0
    ntot = 0

    for _ in range(M):
        x = gen_x(n, rng)
        e = rng.exponential(size=n)
        uc = rng.uniform(size=n)
        t = event_times(x, e, gamma)
        if q > 0:
            c = censor(mech, uc, params[(mech, q)])
            y = np.minimum(t, c)
            status = (t <= c).astype(int)
        else:
            y, status = t, np.ones(n, dtype=int)
        cens += 1.0 - float(status.mean())
        events += float(status.sum())

        u = candidate_u(y, x, theta)
        try:
            N, E, _ = a_calibration_counts(u, status, K)
        except Exception:
            continue
        a_val, g_val = a_statistic(N, E), g_statistic(N, E)
        if np.isfinite(a_val) and np.isfinite(g_val):
            ntot += 1
            min_e += float(E.min()); empty += float(np.sum(N == 0))
            nobs += float(N.sum()); nexp += float(E.sum())
            ra, rg = a_val > crit, g_val > crit
            pair += 1
            both += int(ra and rg); only_a += int(ra and not rg); only_g += int(rg and not ra)
            for m, v in (("A", a_val), ("G", g_val)):
                val[m] += 1; ssum[m] += v; rej[m] += int(v > crit)

    diff = (only_g - only_a) / pair if pair else float("nan")
    diff_se = (math.sqrt(max((only_g + only_a) / pair - diff ** 2, 0.0) / pair)
               if pair else float("nan"))
    rows = []
    for m in ("A", "G"):
        v = val[m]
        p = rej[m] / v if v else float("nan")
        lo, hi = wilson(rej[m], v)
        rows.append({
            "mechanism": mech, "n": n, "target_censoring_percent": q,
            "misspecification": "nph_fixed_ph", "gamma": gamma, "method": m,
            "df": K, "alpha": alpha, "theoretical_critical": crit,
            "rejection_count": rej[m], "valid_repetitions": v,
            "requested_repetitions": M, "rejection_probability": p,
            "mcse": math.sqrt(p * (1 - p) / v) if v else float("nan"),
            "ci95_low": lo, "ci95_high": hi,
            "mean_statistic": ssum[m] / v if v else float("nan"),
            "pair_valid_repetitions": pair, "n_both": both,
            "n_only_A": only_a, "n_only_G": only_g,
            "diff_G_minus_A": diff, "diff_se_paired": diff_se,
            "mean_realized_censoring": cens / M, "mean_event_count": events / M,
            "mean_min_E": min_e / ntot if ntot else float("nan"),
            "mean_n_empty": empty / ntot if ntot else float("nan"),
            "mean_observed_total": nobs / ntot if ntot else float("nan"),
            "mean_expected_total": nexp / ntot if ntot else float("nan"),
        })
    return pd.DataFrame(rows)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--sample-sizes", nargs="+", type=int, default=[50, 100, 500])
    p.add_argument("--censoring-rates", nargs="+", type=int,
                   default=list(range(0, 100, 5)))
    p.add_argument("--mechanisms", nargs="+", choices=["Memoryless", "Uniform"],
                   default=["Memoryless", "Uniform"])
    p.add_argument("--gamma", type=float, default=3.0,
                   help="strength of the time-varying effect of X3 in the DGP "
                        "(default 3: uncensored power about 25%% at n=100 and "
                        "95%% at n=500, so that censoring effects are visible)")
    p.add_argument("--n-train", type=int, default=20000)
    p.add_argument("--repetitions", type=int, default=1000)
    p.add_argument("--n-intervals", type=int, default=10)
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--jobs", type=int, default=14)
    p.add_argument("--seed", type=int, default=20261020)
    p.add_argument("--calibration-n", type=int, default=100000)
    p.add_argument("--output-dir", type=Path, default=Path("outputs/nph_fixed_ph"))
    return p.parse_args()


def main():
    a = parse_args()
    for var in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "NUMEXPR_NUM_THREADS"]:
        os.environ.setdefault(var, "1")
    if a.gamma <= -1.0:
        raise ValueError("gamma must be > -1.")
    out = a.output_dir.resolve(); out.mkdir(parents=True, exist_ok=True)

    theta, converged = fit_ph_model(a.gamma, a.n_train, a.seed)
    names = ["b0", "beta1", "beta2", "beta3", "beta4", "log_rho"]
    par = pd.DataFrame([{**dict(zip(names, theta)), "rho": math.exp(theta[-1]),
                         "gamma": a.gamma, "n_train": a.n_train,
                         "converged": converged}])
    par.to_csv(out / "ph_model_parameters.csv", index=False)
    print("[INFO] Frozen PH model:", {k: round(float(v), 4) for k, v in zip(names, theta)},
          "| rho =", round(math.exp(theta[-1]), 4), "| converged:", converged)

    # misfit of the frozen model on a large uncensored sample (PIT deciles)
    rng = np.random.default_rng(np.random.SeedSequence([a.seed, 888]))
    xv = gen_x(200000, rng)
    tv = event_times(xv, rng.exponential(size=200000), a.gamma)
    h, _ = np.histogram(candidate_u(tv, xv, theta), bins=10, range=(0, 1))
    print("[INFO] PIT deciles of the frozen model, uncensored (uniform = 10% each):",
          np.round(h / h.sum(), 3).tolist())

    # censoring parameters: calibrated on the NPH data-generating model
    rng = np.random.default_rng(np.random.SeedSequence([a.seed, 4242]))
    xc = gen_x(a.calibration_n, rng)
    tc = event_times(xc, rng.exponential(size=a.calibration_n), a.gamma)
    uc = rng.uniform(size=a.calibration_n)
    params, rows = {}, []
    for mech in a.mechanisms:
        for q in a.censoring_rates:
            if q == 0:
                continue
            par_q = calibrate(mech, tc, q / 100.0, uc)
            params[(mech, q)] = par_q
            rows.append({"mechanism": mech, "q": q, "parameter": par_q})
    pd.DataFrame(rows).to_csv(out / "censoring_parameters.csv", index=False)

    cfgs = [(m, q, n) for m in a.mechanisms for q in a.censoring_rates
            for n in a.sample_sizes]
    print(f"[INFO] Configurations: {len(cfgs)} | repetitions: {a.repetitions}")
    res = Parallel(n_jobs=a.jobs, backend="loky", batch_size=1, verbose=10)(
        delayed(run_config)(m, q, n, params, theta, a.gamma, a.repetitions,
                            a.n_intervals, a.alpha, a.seed)
        for m, q, n in cfgs)
    summary = pd.concat(res, ignore_index=True)
    summary.to_csv(out / "nph_fixed_ph_power_summary.csv", index=False)
    print("[INFO] Summary:", out / "nph_fixed_ph_power_summary.csv")
    print("[DONE]")


if __name__ == "__main__":
    main()