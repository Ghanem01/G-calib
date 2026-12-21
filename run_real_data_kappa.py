#!/usr/bin/env python3
"""
Controlled miscalibration on real survival data, with INDEPENDENT censoring
generated from the true event times.

Only the covariates and the true event times of the real datasets are used
(one derived file per dataset: covariates + `true_time`/`time`); the censoring
stored in the files is ignored. For every (dataset, split, model):
  1. split the subjects 70% / 30% (as in run_real_data_calibration.py);
  2. train the model ONCE on the uncensored training data (true event times,
     all indicators = 1);
  3. perturb its predictions:   S_kappa(t | x) = S(t | x) ** kappa
     (kappa = 1: unperturbed fitted model; kappa != 1: calibration error that
     keeps the ranking of the subjects unchanged);
  4. for every censoring level q, censoring realization r, sample size n and
     subsample b, evaluate A- and G-calibration on the n test subjects on the
     SAME counts (N_k, E_k):
        Standard : Y = min(T, C), delta = 1{T <= C}, with C independent of T;
        Oracle   : true event times, all indicators set to 1.

Censoring: C ~ Exp(rate) (memoryless, default) or C ~ U(0, b), independent of
T and of the covariates; the parameter is calibrated per dataset so that
P(C < T) = q, using the true times of all subjects. A realization r is one
independent draw of C for all subjects; it is the same for every split, model,
subsample and kappa.

Shared code (A/G counts and statistics, Weibull fit, split) is imported from
run_real_data_calibration.py, which must be in the same folder.

kappa = 1 is the unperturbed fitted model, NOT a known null hypothesis. The
subjects are those with an observed event in the original data.
"""

from __future__ import annotations

import argparse
import gc
import os
import sys
import zlib
from pathlib import Path
from typing import Dict, List

# make the shared module importable here AND in the joblib worker processes
_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
os.environ["PYTHONPATH"] = _HERE + os.pathsep + os.environ.get("PYTHONPATH", "")

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.optimize import brentq

import run_real_data_calibration as base


def load_arrays(path_str: str):
    df = base.load_file(Path(path_str))
    cov = base.covariate_columns(df)
    X = df[cov].to_numpy(dtype=float)
    if np.any(~np.isfinite(X)):
        raise ValueError(f"{path_str}: non-finite covariate values.")
    return cov, X, base.oracle_times(df)


# ------------------------------------------------------------------
# Independent censoring calibrated on the true times
# ------------------------------------------------------------------

def calibrate_censoring(mechanism: str, t: np.ndarray, q: float) -> float:
    """Parameter such that mean_i P(C < T_i | T_i) = q."""
    if mechanism == "exponential":
        def f(rate):
            return float(np.mean(-np.expm1(-rate * t)) - q)
        hi = 1.0 / float(np.mean(t))
        while f(hi) < 0.0:
            hi *= 2.0
        return float(brentq(f, 1e-14, hi, xtol=1e-16, rtol=1e-12))
    if mechanism == "uniform":
        def f(b):
            return float(np.mean(np.minimum(1.0, t / b)) - q)
        lo, hi = float(np.min(t)) * 1e-3, float(np.max(t))
        while f(hi) > 0.0:
            hi *= 2.0
        return float(brentq(f, lo, hi, xtol=1e-12, rtol=1e-12))
    raise ValueError(mechanism)


def draw_censoring(mechanism: str, param: float, n: int, rng) -> np.ndarray:
    if mechanism == "exponential":
        return rng.exponential(1.0 / param, size=n)
    return rng.uniform(0.0, param, size=n)


# ------------------------------------------------------------------
# Models: S(t_i | x_i) for the test subjects at arbitrary times t_i
# ------------------------------------------------------------------

class WeibullModel:
    def __init__(self, theta, design_test):
        self.theta, self.B = theta, design_test

    def surv_at(self, t: np.ndarray) -> np.ndarray:
        return base.weibull_survival(self.theta, self.B, t)


class RSFModel:
    def __init__(self, surv_full: np.ndarray, grid: np.ndarray):
        self.surv, self.grid = surv_full, grid       # S(0)=1 prepended

    def surv_at(self, t: np.ndarray) -> np.ndarray:
        return np.array(
            [np.interp(t[i], self.grid, self.surv[i]) for i in range(len(t))]
        )


def fit_rsf(Xtr, ttr, dtr, Xte, seed, grid, n_trees, inner_frac):
    from sksurv.ensemble import RandomSurvivalForest
    from sksurv.util import Surv

    def make(leaf, rs):
        return RandomSurvivalForest(
            n_estimators=n_trees, min_samples_leaf=int(leaf),
            max_features="sqrt", n_jobs=1, random_state=rs,
        )

    ytr = Surv.from_arrays(event=dtr.astype(bool), time=ttr)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(ttr))
    n_val = int(round(inner_frac * len(ttr)))
    val, fit = perm[:n_val], perm[n_val:]

    best_leaf, best_score = grid[len(grid) // 2], -np.inf
    for leaf in grid:
        m = None
        try:
            m = make(leaf, seed).fit(Xtr[fit], ytr[fit])
            sc = float(m.score(Xtr[val], ytr[val]))
        except Exception:
            continue
        finally:
            del m           # free the forest before the next fit (peak memory)
            gc.collect()
        if np.isfinite(sc) and sc > best_score:
            best_leaf, best_score = leaf, sc

    rsf = make(best_leaf, seed).fit(Xtr, ytr)
    surv = rsf.predict_survival_function(Xte, return_array=True)
    grid_t = np.concatenate([[0.0], np.asarray(rsf.unique_times_, dtype=float)])
    full = np.concatenate([np.ones((len(Xte), 1)), surv], axis=1)
    return RSFModel(full, grid_t), int(best_leaf)


def fit_model(model, X, t_orc, tr, te, j_single, pen, seed, rsf_grid, rsf_trees):
    ttr = t_orc[tr]
    dtr = np.ones(len(tr), dtype=int)
    if model in ("weibull1", "weibull_full"):
        cols = [j_single] if model == "weibull1" else list(range(X.shape[1]))
        A, B = base.prepare_design(X[tr][:, cols], X[te][:, cols])
        res = base.fit_weibull(A, ttr, dtr, pen)
        if not np.all(np.isfinite(res.x)):
            raise RuntimeError("Weibull fit returned non-finite parameters.")
        return WeibullModel(res.x, B), bool(res.success), np.nan
    if model == "rsf":
        mdl, leaf = fit_rsf(X[tr], ttr, dtr, X[te], seed, rsf_grid, rsf_trees,
                            inner_frac=15.0 / 70.0)
        return mdl, True, leaf
    raise ValueError(model)


# ------------------------------------------------------------------
# One task = (dataset, split, model)
# ------------------------------------------------------------------

def run_task(
    source_file: str, dataset: str, split: int, model: str,
    qs: List[int], n_repl: int, mechanism: str, params: Dict[int, float],
    sample_sizes: List[int], kappas: List[float], n_sub: int, single_cov: str,
    k: int, test_frac: float, pen: float, rsf_grid: List[int], rsf_trees: int,
    base_seed: int,
) -> pd.DataFrame:
    code = zlib.crc32(dataset.encode())
    cov, X, t_orc = load_arrays(source_file)
    tr, te = base.split_indices(len(X), base_seed, dataset, split, test_frac)
    seed = int(np.random.SeedSequence([base_seed, code, split, 11])
               .generate_state(1)[0] % (2 ** 31 - 1))

    try:
        mdl, converged, leaf = fit_model(
            model, X, t_orc, tr, te, cov.index(single_cov), pen, seed,
            rsf_grid, rsf_trees,
        )
    except Exception as exc:
        return pd.DataFrame([{
            "dataset": dataset, "model": model, "split": split,
            "fit_ok": False, "error": str(exc)[:200],
        }])

    S_orc = mdl.surv_at(t_orc[te])
    rows = []
    for q in qs:
        for repl in range(1, n_repl + 1):
            rng_c = np.random.default_rng(
                np.random.SeedSequence([base_seed, code, q, repl, 99]))
            C = draw_censoring(mechanism, params[q], len(X), rng_c)
            y_te = np.maximum(np.minimum(t_orc, C)[te], 1e-8)
            d_te = (t_orc <= C).astype(int)[te]
            S_std = mdl.surv_at(y_te)

            for n in sample_sizes:
                if n > len(te):
                    continue
                for b in range(n_sub):
                    rng = np.random.default_rng(
                        np.random.SeedSequence([base_seed, code, split, n, b]))
                    idx = rng.choice(len(te), size=n, replace=False)
                    d_sub = d_te[idx]
                    ones = np.ones(n, dtype=int)

                    for kap in kappas:
                        u_std = np.clip(1.0 - S_std[idx] ** kap, 0.0, 1.0)
                        u_orc = np.clip(1.0 - S_orc[idx] ** kap, 0.0, 1.0)
                        std = base.evaluate(u_std, d_sub, k)
                        orc = base.evaluate(u_orc, ones, k)
                        rows.append({
                            "dataset": dataset, "model": model, "split": split,
                            "q": q, "repl": repl, "n": n, "sub": b,
                            "kappa": kap, "events": int(d_sub.sum()),
                            "cens_sub": 1.0 - float(d_sub.mean()),
                            "p_A_std": std["p_A"], "p_G_std": std["p_G"],
                            "p_A_orc": orc["p_A"], "p_G_orc": orc["p_G"],
                            "min_E_std": std["min_E"],
                            "n_empty_std": std["n_empty"],
                            "fit_ok": True, "rsf_leaf": leaf,
                            "converged": converged, "error": "",
                        })
    return pd.DataFrame(rows)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--datasets", nargs="+", default=["flchain"])
    p.add_argument("--source-tau", type=int, default=20,
                   help="which derived file provides covariates and true times")
    p.add_argument("--source-repl", type=int, default=1)
    p.add_argument("--censoring-rates", nargs="+", type=int, default=[20, 50, 70],
                   help="target censoring percentages q")
    p.add_argument("--censoring", choices=["exponential", "uniform"],
                   default="exponential")
    p.add_argument("--n-repl", type=int, default=5,
                   help="independent censoring realizations per q")
    p.add_argument("--splits", type=int, default=10)
    p.add_argument("--subsamples", type=int, default=20,
                   help="subsamples of size n per split")
    p.add_argument("--sample-sizes", nargs="+", type=int, default=[100, 250, 500])
    p.add_argument("--kappas", nargs="+", type=float,
                   default=[0.6, 0.8, 1.0, 1.2, 1.4])
    p.add_argument("--models", nargs="+",
                   choices=["weibull1", "weibull_full", "rsf"],
                   default=["rsf", "weibull_full", "weibull1"])
    p.add_argument("--single-covariate", nargs="*", default=[],
                   help="dataset=column pairs")
    p.add_argument("--n-intervals", type=int, default=10)
    p.add_argument("--test-frac", type=float, default=0.3)
    p.add_argument("--penalizer", type=float, default=0.01)
    p.add_argument("--rsf-trees", type=int, default=200)
    p.add_argument("--rsf-grid", nargs="+", type=int, default=[5, 15, 30])
    p.add_argument("--seed", type=int, default=20261003)
    p.add_argument("--jobs", type=int, default=14)
    p.add_argument("--max-runs", type=int, default=None,
                   help="only the first N (dataset, split) pairs (smoke test)")
    p.add_argument("--output-dir", type=Path,
                   default=Path("outputs/real_data_kappa_indep"))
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

    qs = list(args.censoring_rates)
    source, single, params, n_rows, info = {}, {}, {}, {}, []
    print("[INFO] Loading covariates and true event times...")
    for ds in args.datasets:
        path = base.data_path(args.data_dir, ds, args.source_tau, args.source_repl)
        if not path.exists():
            raise FileNotFoundError(path)
        cov, X, t_orc = load_arrays(str(path))
        source[ds], n_rows[ds] = str(path), len(X)
        single[ds] = base.pick_single_covariate(cov, ds, mapping)
        params[ds] = {}
        for q in qs:
            par = calibrate_censoring(args.censoring, t_orc, q / 100.0)
            params[ds][q] = par
            C = draw_censoring(
                args.censoring, par, len(t_orc),
                np.random.default_rng(np.random.SeedSequence(
                    [args.seed, zlib.crc32(ds.encode()), q, 1, 99])))
            info.append({
                "dataset": ds, "q": q, "mechanism": args.censoring,
                "parameter": par, "n_subjects": len(t_orc),
                "realized_censoring_repl1": float(np.mean(C < t_orc)),
                "median_true_time": float(np.median(t_orc)),
            })
        n_test = int(round(args.test_frac * len(X)))
        print(f"[INFO] {ds}: {len(X)} subjects, test set {n_test}, "
              f"single covariate = {single[ds]}")
        too_big = [n for n in args.sample_sizes if n > 0.8 * n_test]
        if too_big:
            print(f"[WARN] {ds}: sample sizes {too_big} exceed 80% of the test "
                  "set; subsamples overlap heavily and are strongly dependent.")
    info = pd.DataFrame(info)
    info.to_csv(out / "censoring_parameters.csv", index=False)
    print(info.round(4).to_string(index=False))

    pairs = [(ds, s) for ds in args.datasets for s in range(args.splits)]
    if args.max_runs is not None:
        pairs = pairs[: args.max_runs]
    cost = {"rsf": 100.0, "weibull_full": 1.0, "weibull1": 0.5}
    tasks = [(ds, s, m) for ds, s in pairs for m in args.models]
    tasks.sort(key=lambda t: -(n_rows[t[0]] * cost[t[2]]))

    try:
        n_visible = len(os.sched_getaffinity(0))
    except AttributeError:
        n_visible = os.cpu_count()
    n_eval = (len(qs) * args.n_repl * len(args.sample_sizes)
              * args.subsamples * len(args.kappas))
    print(f"[INFO] Tasks: {len(tasks)} (dataset, split, model), "
          f"{n_eval} evaluations per task")
    print(f"[INFO] Workers: {args.jobs} | CPUs visible: {n_visible}")
    print(f"[INFO] censoring: {args.censoring} | q = {qs} | "
          f"kappas: {args.kappas} | sample sizes: {args.sample_sizes}")

    results = Parallel(n_jobs=args.jobs, backend="loky", batch_size=1, verbose=10)(
        delayed(run_task)(
            source[ds], ds, s, m, qs, args.n_repl, args.censoring, params[ds],
            args.sample_sizes, args.kappas, args.subsamples, single[ds],
            args.n_intervals, args.test_frac, args.penalizer, args.rsf_grid,
            args.rsf_trees, args.seed,
        )
        for ds, s, m in tasks
    )

    runs = pd.concat(results, ignore_index=True)
    path = out / "real_data_kappa_runs.csv"
    runs.to_csv(path, index=False)
    print("[INFO] Runs:", path, f"({len(runs)} rows)")
    n_fail = int((~runs["fit_ok"]).sum())
    print(f"[INFO] Failed fits: {n_fail} / {len(tasks)} tasks")
    if n_fail:
        print(runs.loc[~runs["fit_ok"], ["dataset", "model", "split", "error"]]
              .drop_duplicates().head(10).to_string(index=False))
    print("[DONE]")


if __name__ == "__main__":
    main()
