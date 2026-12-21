#!/usr/bin/env python3
"""
Real-data experiment: stability of A-calibration and G-calibration verdicts
under controlled censoring.

Input files (one per dataset, censoring level tau and replication):
    <data-dir>/<name>/<name>_<tau>_repl_<k>.csv
with columns: covariates, `event`, `time`, `true_time`.

For every (dataset, tau, replication, split, model):
  1. split the subjects 70% / 30% (the split depends only on the dataset and the
     split index, so the same subjects are used for all tau and replications);
  2. train the model on the censored training data;
  3. on the test data compute the A and G statistics twice:
       Standard : observed times and event indicators (censored data);
       Oracle   : true event times, all indicators set to 1,
     with the SAME fitted model;
  4. store statistics and p-values (chi-square with K degrees of freedom).

Models:
    weibull1     Weibull AFT with a single covariate
    weibull_full Weibull AFT with all covariates (standardized)
    rsf          random survival forest (scikit-survival)

The A and G implementations (counts and statistics) are copied verbatim from
the simulation script.
"""

from __future__ import annotations

import argparse
import math
import os
import re
import zlib
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.optimize import minimize
from scipy.stats import chi2

RESERVED = {"event", "time", "true_time"}

# covariate used by the single-covariate Weibull model (override with
# --single-covariate dataset=column)
DEFAULT_SINGLE_COVARIATE = {
    "metabric": "age_at_diagnosis",
    "flchain": "age",
    "support": "age",
}


# ------------------------------------------------------------------
# A- and G-calibration (verbatim from the simulation script)
# ------------------------------------------------------------------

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


# ------------------------------------------------------------------
# Data
# ------------------------------------------------------------------

def data_path(data_dir: Path, name: str, tau: int, repl: int) -> Path:
    return data_dir / name / f"{name}_{tau}_repl_{repl}.csv"


def load_file(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    missing = RESERVED - set(df.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    drop = [c for c in df.columns if c.startswith("Unnamed")]
    if drop:
        df = df.drop(columns=drop)
    return df


def covariate_columns(df: pd.DataFrame) -> List[str]:
    return [c for c in df.columns if c not in RESERVED]


def oracle_times(df: pd.DataFrame) -> np.ndarray:
    """T for event subjects, true_time for censored subjects."""
    event = df["event"].to_numpy().astype(int)
    t = df["time"].to_numpy(dtype=float)
    tt = df["true_time"].to_numpy(dtype=float)
    out = np.where(event == 1, t, tt)
    if np.any(~np.isfinite(out)):
        raise ValueError("true_time is missing for some censored subjects.")
    return np.maximum(out, 1e-8)


def pick_single_covariate(
    columns: List[str],
    dataset: str,
    mapping: Dict[str, str],
) -> str:
    """
    Single covariate of the one-covariate Weibull model.
    Priority: user mapping, then a column named exactly `age`, then the first
    column in which `age` is a whole word (e.g. `age_at_diagnosis`, `Age at
    surgery`), which excludes names such as `tumor_stage` or `percentage`.
    """
    mapping = {**DEFAULT_SINGLE_COVARIATE, **mapping}
    if dataset in mapping:
        if mapping[dataset] not in columns:
            raise ValueError(
                f"{dataset}: covariate {mapping[dataset]!r} not in columns "
                f"{columns}. Use --single-covariate {dataset}=<column>."
            )
        return mapping[dataset]

    exact = [c for c in columns if c.lower() == "age"]
    if exact:
        return exact[0]

    word = [c for c in columns if re.search(r"(^|[^a-z])age([^a-z]|$)", c.lower())]
    if word:
        if len(word) > 1:
            print(f"[WARN] {dataset}: several age-like columns {word}; "
                  f"using {word[0]!r}. Use --single-covariate to override.")
        return word[0]

    raise ValueError(
        f"{dataset}: no column named age or containing the word 'age'. "
        f"Use --single-covariate {dataset}=<column>. Columns: {columns}"
    )


def split_indices(
    n: int,
    base_seed: int,
    dataset: str,
    split: int,
    test_frac: float,
) -> Tuple[np.ndarray, np.ndarray]:
    code = zlib.crc32(dataset.encode())
    rng = np.random.default_rng(np.random.SeedSequence([base_seed, code, split]))
    perm = rng.permutation(n)
    n_test = int(round(test_frac * n))
    return perm[n_test:], perm[:n_test]


# ------------------------------------------------------------------
# Weibull AFT by maximum likelihood (scipy)
#   log T = eta + (1/rho) * W,  eta = b0 + x'beta,  S(t|x)=exp(-(t e^{-eta})^rho)
# ------------------------------------------------------------------

def _weibull_objective(theta, X, lt, d, pen):
    n, p = X.shape
    b0 = theta[0]
    beta = theta[1:1 + p]
    s = theta[-1]
    rho = math.exp(s)

    eta = b0 + X @ beta
    z = np.clip(rho * (lt - eta), -50.0, 50.0)
    r = np.exp(z)
    ll = d * (s - eta + (rho - 1.0) * (lt - eta)) - r
    f = -np.mean(ll) + 0.5 * pen * float(beta @ beta)

    g_eta = -rho * (r - d) / n               # d(-mean ll)/d eta
    g_b0 = np.sum(g_eta)
    g_beta = X.T @ g_eta + pen * beta
    g_s = -np.mean(d + rho * (lt - eta) * (d - r))
    return f, np.concatenate([[g_b0], g_beta, [g_s]])


def fit_weibull(X: np.ndarray, t: np.ndarray, d: np.ndarray, pen: float):
    lt = np.log(np.maximum(t, 1e-8))
    p = X.shape[1]
    theta0 = np.zeros(p + 2)
    theta0[0] = float(np.mean(lt))
    bounds = [(None, None)] * (p + 1) + [(-4.0, 4.0)]
    res = minimize(
        _weibull_objective,
        theta0,
        args=(X, lt, d.astype(float), pen),
        jac=True,
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": 2000, "maxfun": 5000},
    )
    return res


def weibull_survival(theta: np.ndarray, X: np.ndarray, t: np.ndarray) -> np.ndarray:
    p = X.shape[1]
    eta = theta[0] + X @ theta[1:1 + p]
    rho = math.exp(theta[-1])
    z = np.clip(rho * (np.log(np.maximum(t, 1e-8)) - eta), -50.0, 50.0)
    return np.exp(-np.exp(z))


def prepare_design(Xtr: np.ndarray, Xte: np.ndarray):
    mu = Xtr.mean(axis=0)
    sd = Xtr.std(axis=0)
    keep = sd > 0
    if not np.any(keep):
        raise ValueError("No non-constant covariate in the training set.")
    return (Xtr[:, keep] - mu[keep]) / sd[keep], (Xte[:, keep] - mu[keep]) / sd[keep]


def run_weibull(Xtr, ttr, dtr, Xte, t_std, t_orc, pen):
    A, B = prepare_design(Xtr, Xte)
    res = fit_weibull(A, ttr, dtr, pen)
    if not np.all(np.isfinite(res.x)):
        raise RuntimeError("Weibull fit returned non-finite parameters.")
    s_std = weibull_survival(res.x, B, t_std)
    s_orc = weibull_survival(res.x, B, t_orc)
    return s_std, s_orc, bool(res.success)


# ------------------------------------------------------------------
# Random survival forest (scikit-survival)
# ------------------------------------------------------------------

def _rsf_surv_at(rsf, X: np.ndarray, t_list: List[np.ndarray]) -> List[np.ndarray]:
    """S(t_i | x_i) for several time vectors, with a single forest prediction
    (linear interpolation of the step function, S(0)=1)."""
    surv = rsf.predict_survival_function(X, return_array=True)
    grid = np.concatenate([[0.0], np.asarray(rsf.unique_times_, dtype=float)])
    outs = [np.empty(len(t), dtype=float) for t in t_list]
    for i in range(len(X)):
        row = np.concatenate([[1.0], surv[i]])
        for out, t in zip(outs, t_list):
            out[i] = np.interp(t[i], grid, row)
    return outs


def run_rsf(Xtr, ttr, dtr, Xte, t_std, t_orc, seed, grid, n_trees, inner_frac):
    from sksurv.ensemble import RandomSurvivalForest
    from sksurv.util import Surv

    def make(leaf, rs):
        return RandomSurvivalForest(
            n_estimators=n_trees,
            min_samples_leaf=int(leaf),
            max_features="sqrt",
            n_jobs=1,
            random_state=rs,
        )

    ytr = Surv.from_arrays(event=dtr.astype(bool), time=ttr)

    # hyperparameter selection on an inner split of the training set
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(ttr))
    n_val = int(round(inner_frac * len(ttr)))
    val, fit = perm[:n_val], perm[n_val:]

    best_leaf, best_score = grid[len(grid) // 2], -np.inf
    for leaf in grid:
        try:
            m = make(leaf, seed).fit(Xtr[fit], ytr[fit])
            sc = float(m.score(Xtr[val], ytr[val]))
        except Exception:
            continue
        if np.isfinite(sc) and sc > best_score:
            best_leaf, best_score = leaf, sc

    rsf = make(best_leaf, seed).fit(Xtr, ytr)
    s_std, s_orc = _rsf_surv_at(rsf, Xte, [t_std, t_orc])
    return s_std, s_orc, True, int(best_leaf)


# ------------------------------------------------------------------
# Evaluation of one (model, test set)
# ------------------------------------------------------------------

def evaluate(u: np.ndarray, status: np.ndarray, k: int) -> Dict[str, float]:
    out = {
        "X2_A": np.nan, "G_A": np.nan, "p_A": np.nan, "p_G": np.nan,
        "min_E": np.nan, "n_empty": np.nan, "sum_N": np.nan, "sum_E": np.nan,
    }
    try:
        N, E, _ = a_calibration_counts(u, status, k)
    except Exception:
        return out
    a_val = a_statistic(N, E)
    g_val = g_statistic(N, E)
    out["X2_A"], out["G_A"] = a_val, g_val
    out["p_A"] = float(chi2.sf(a_val, k)) if np.isfinite(a_val) else np.nan
    out["p_G"] = float(chi2.sf(g_val, k)) if np.isfinite(g_val) else np.nan
    out["min_E"] = float(np.min(E))
    out["n_empty"] = int(np.sum(N == 0))
    out["sum_N"], out["sum_E"] = float(np.sum(N)), float(np.sum(E))
    return out


def run_one(
    data_dir: Path,
    dataset: str,
    tau: int,
    repl: int,
    split: int,
    models: List[str],
    single_cov: str,
    k: int,
    test_frac: float,
    pen: float,
    rsf_grid: List[int],
    rsf_trees: int,
    base_seed: int,
    train_on: str,
) -> pd.DataFrame:
    df = load_file(data_path(data_dir, dataset, tau, repl))
    cov = covariate_columns(df)
    X = df[cov].to_numpy(dtype=float)
    if np.any(~np.isfinite(X)):
        raise ValueError(f"{dataset}: non-finite covariate values.")

    event = df["event"].to_numpy().astype(int)
    time = np.maximum(df["time"].to_numpy(dtype=float), 1e-8)
    t_orc_all = oracle_times(df)

    tr, te = split_indices(len(df), base_seed, dataset, split, test_frac)
    code = zlib.crc32(dataset.encode())
    seed = int(
        np.random.SeedSequence([base_seed, code, tau, repl, split, 7])
        .generate_state(1)[0] % (2 ** 31 - 1)
    )

    j_single = cov.index(single_cov)
    rows = []

    # training data: the censored data (default) or the uncensored data
    # (true times, all indicators = 1), which makes the fitted model identical
    # across tau and replications
    if train_on == "oracle":
        t_train, d_train = t_orc_all[tr], np.ones(len(tr), dtype=int)
    else:
        t_train, d_train = time[tr], event[tr]

    for model in models:
        base = {
            "dataset": dataset, "tau": tau, "repl": repl, "split": split,
            "model": model, "n_train": len(tr), "n_test": len(te),
            "train_on": train_on, "events_train": int(d_train.sum()),
            "events_test": int(event[te].sum()),
            "fit_ok": True, "converged": True, "rsf_leaf": np.nan,
            "error": "",
        }
        try:
            if model == "weibull1":
                cols = [j_single]
            else:
                cols = list(range(X.shape[1]))

            if model in ("weibull1", "weibull_full"):
                s_std, s_orc, conv = run_weibull(
                    X[tr][:, cols], t_train, d_train,
                    X[te][:, cols], time[te], t_orc_all[te], pen,
                )
                base["converged"] = conv
            elif model == "rsf":
                s_std, s_orc, conv, leaf = run_rsf(
                    X[tr], t_train, d_train, X[te],
                    time[te], t_orc_all[te], seed, rsf_grid, rsf_trees,
                    inner_frac=15.0 / 70.0,
                )
                base["rsf_leaf"] = leaf
            else:
                raise ValueError(model)

            u_std = np.clip(1.0 - s_std, 0.0, 1.0)
            u_orc = np.clip(1.0 - s_orc, 0.0, 1.0)
            std = evaluate(u_std, event[te], k)
            orc = evaluate(u_orc, np.ones(len(te), dtype=int), k)
        except Exception as exc:                      # keep the run, flag it
            base["fit_ok"] = False
            base["error"] = str(exc)[:200]
            std = evaluate(np.array([np.nan]), np.array([0]), k)
            orc = dict(std)

        row = dict(base)
        for key, val in std.items():
            row[f"{key}_std"] = val
        for key, val in orc.items():
            row[f"{key}_orc"] = val
        rows.append(row)

    return pd.DataFrame(rows)


# ------------------------------------------------------------------
# Sanity checks on the input files
# ------------------------------------------------------------------

def check_files(data_dir, datasets, taus, repls, mapping):
    rows = []
    single = {}
    for ds in datasets:
        ref_cov = ref_orc = ref_cols = None
        for tau in taus:
            for repl in repls:
                path = data_path(data_dir, ds, tau, repl)
                if not path.exists():
                    raise FileNotFoundError(path)
                df = load_file(path)
                cov = covariate_columns(df)
                X = df[cov].to_numpy(dtype=float)
                orc = oracle_times(df)
                if ref_cov is None:
                    ref_cov, ref_orc, ref_cols = X, orc, cov
                    single[ds] = pick_single_covariate(cov, ds, mapping)
                aligned = (
                    cov == ref_cols
                    and X.shape == ref_cov.shape
                    and np.allclose(X, ref_cov, equal_nan=True)
                    and np.allclose(orc, ref_orc)
                )
                cens = float(1.0 - df["event"].mean())
                rows.append({
                    "dataset": ds, "tau": tau, "repl": repl,
                    "n_rows": len(df), "n_events": int(df["event"].sum()),
                    "censoring_rate": cens, "aligned_with_first_file": aligned,
                    "single_covariate": single[ds],
                })
    return pd.DataFrame(rows), single


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--datasets", nargs="+",
                   default=["metabric", "flchain", "support"])
    p.add_argument("--taus", nargs="+", type=int, default=[20, 50, 70])
    p.add_argument("--repls", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    p.add_argument("--splits", type=int, default=10)
    p.add_argument("--models", nargs="+",
                   choices=["weibull1", "weibull_full", "rsf"],
                   default=["weibull1", "weibull_full", "rsf"])
    p.add_argument("--single-covariate", nargs="*", default=[],
                   help="dataset=column pairs, e.g. metabric=age_at_diagnosis")
    p.add_argument("--train-on", choices=["censored", "oracle"],
                   default="censored",
                   help="censored: train on the censored data (default); "
                        "oracle: train on the true times with all indicators=1")
    p.add_argument("--n-intervals", type=int, default=10)
    p.add_argument("--test-frac", type=float, default=0.3)
    p.add_argument("--penalizer", type=float, default=0.01)
    p.add_argument("--rsf-trees", type=int, default=200)
    p.add_argument("--rsf-grid", nargs="+", type=int, default=[5, 15, 30])
    p.add_argument("--seed", type=int, default=20261001)
    p.add_argument("--jobs", type=int, default=32)
    p.add_argument("--max-runs", type=int, default=None,
                   help="run only the first N tasks (smoke test)")
    p.add_argument("--output-dir", type=Path,
                   default=Path("outputs/real_data_calibration"))
    return p.parse_args()


def main():
    args = parse_args()

    for var in ["OMP_NUM_THREADS", "MKL_NUM_THREADS",
                "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
        os.environ.setdefault(var, "1")

    mapping = {}
    for item in args.single_covariate:
        name, col = item.split("=", 1)
        mapping[name.strip()] = col.strip()

    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)

    print("[INFO] Checking input files...")
    checks, single = check_files(
        args.data_dir, args.datasets, args.taus, args.repls, mapping
    )
    checks.to_csv(out / "file_checks.csv", index=False)
    print(checks.groupby(["dataset", "tau"]).agg(
        n_rows=("n_rows", "first"),
        n_events=("n_events", "mean"),
        censoring_rate=("censoring_rate", "mean"),
        aligned=("aligned_with_first_file", "all"),
    ).round(3).to_string())
    if not checks["aligned_with_first_file"].all():
        print("[WARN] Some files are not row-aligned with the first file: the "
              "same split index does not select the same subjects across tau "
              "and replications.")
    print("[INFO] Single covariate:", single)
    print("[INFO] Training data:", args.train_on)

    base = [
        (ds, tau, repl, s)
        for ds in args.datasets
        for tau in args.taus
        for repl in args.repls
        for s in range(args.splits)
    ]
    if args.max_runs is not None:
        base = base[: args.max_runs]

    # one task per (dataset, tau, repl, split, model): finer granularity gives
    # a better load balance; the slowest tasks (RSF on the largest datasets) are
    # dispatched first. Results do not depend on the task order or grouping.
    n_rows = checks.groupby("dataset")["n_rows"].first().to_dict()
    cost = {"rsf": 100.0, "weibull_full": 1.0, "weibull1": 0.5}
    tasks = [(*b, m) for b in base for m in args.models]
    tasks.sort(key=lambda t: -(n_rows[t[0]] * cost[t[4]]))

    try:
        n_visible = len(os.sched_getaffinity(0))
    except AttributeError:
        n_visible = os.cpu_count()
    print(f"[INFO] Tasks: {len(tasks)} (dataset, tau, repl, split, model)")
    print(f"[INFO] Workers: {args.jobs} | CPUs visible to this process: {n_visible}")
    if args.jobs > n_visible:
        print("[WARN] more workers than visible CPUs.")

    results = Parallel(
        n_jobs=args.jobs, backend="loky", batch_size=1, verbose=10
    )(
        delayed(run_one)(
            args.data_dir, ds, tau, repl, s, [model], single[ds],
            args.n_intervals, args.test_frac, args.penalizer,
            args.rsf_grid, args.rsf_trees, args.seed, args.train_on,
        )
        for ds, tau, repl, s, model in tasks
    )

    runs = pd.concat(results, ignore_index=True)
    path = out / "real_data_runs.csv"
    runs.to_csv(path, index=False)
    print("[INFO] Runs:", path)
    n_fail = int((~runs["fit_ok"]).sum())
    print(f"[INFO] Failed fits: {n_fail} / {len(runs)}")
    if n_fail:
        print(runs.loc[~runs["fit_ok"], ["dataset", "tau", "model", "error"]]
              .drop_duplicates().head(10).to_string(index=False))
    print("[DONE]")


if __name__ == "__main__":
    main()
