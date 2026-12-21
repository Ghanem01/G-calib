#!/usr/bin/env python3
"""
Case study on real survival datasets with their NATURAL censoring, same design as
the case study of Simonsen & Waagepetersen (A-calibration), with G-calibration.

Input: <data-dir>/<name>_original.csv for each dataset (columns: covariates,
`time`, `event`; a `true_time` column, if present, is ignored). Column names are
stripped of surrounding spaces.

For every split (repeated random 70% / 30% splits) and model:
  - the model is trained on the censored training data;
  - on the test data (observed times and event indicators) we compute
      * the A- and G-calibration statistics and p-values, on the SAME counts,
      * Harrell's C-index, with risk = 1 - S_hat(t_ref | x), where t_ref is the
        median observed event time of the training set,
      * the inverse-probability-of-censoring-weighted integrated Brier score (IBS)
        over [q10, q90] of the training event times (50-point grid), with the
        censoring distribution estimated by Kaplan-Meier on the training set
        (weights floored at 0.05), and the IBS of the training Kaplan-Meier
        estimate as an uninformative reference.

Models: weibull1 (single covariate), weibull_full (all covariates), rsf.

There is no known truth here: rejection rates are NOT Type-I errors or powers.
Shared code comes from run_real_data_calibration.py and run_real_data_kappa.py
(same folder).
"""

from __future__ import annotations

import argparse
import os
import sys
import zlib
from pathlib import Path
from typing import Dict, List, Tuple

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
os.environ["PYTHONPATH"] = _HERE + os.pathsep + os.environ.get("PYTHONPATH", "")

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import run_real_data_calibration as base
import run_real_data_kappa as kap


# ------------------------------------------------------------------
# Data
# ------------------------------------------------------------------

def load_dataset(path: Path, time_col: str, event_col: str, drop_cols: List[str]):
    ext = path.suffix.lower()
    if ext == ".csv":
        df = pd.read_csv(path)
    elif ext == ".parquet":
        df = pd.read_parquet(path)          # needs pyarrow
    elif ext in (".pkl", ".pickle"):
        df = pd.read_pickle(path)
    else:
        raise ValueError(f"Unsupported file type: {ext}")
    df.columns = df.columns.astype(str).str.strip()

    for c in (time_col, event_col):
        if c not in df.columns:
            raise ValueError(f"column {c!r} not found; columns: {list(df.columns)}. "
                             "Use --time-col / --event-col.")
    drop = set(drop_cols) | {time_col, event_col, "true_time"}
    drop |= {c for c in df.columns if c.startswith("Unnamed")}
    cov = [c for c in df.columns if c not in drop]

    bad = [c for c in cov if not pd.api.types.is_numeric_dtype(df[c])]
    if bad:
        raise ValueError(f"non-numeric covariates {bad}; encode them or use --drop-cols.")
    nan = {c: int(df[c].isna().sum()) for c in cov + [time_col, event_col]
           if df[c].isna().any()}
    if nan:
        raise ValueError(f"missing values (column: count) {nan}; impute or drop them.")

    event = df[event_col].astype(int).to_numpy()
    if not set(np.unique(event)) <= {0, 1}:
        raise ValueError(f"{event_col} must be 0/1, found {np.unique(event)}.")
    time = np.maximum(df[time_col].to_numpy(dtype=float), 1e-8)
    return cov, df[cov].to_numpy(dtype=float), time, event


# ------------------------------------------------------------------
# Kaplan-Meier, C-index, IBS
# ------------------------------------------------------------------

def km_survival(time: np.ndarray, event: np.ndarray):
    """Kaplan-Meier estimate: (unique event times, survival after each)."""
    order = np.argsort(time, kind="mergesort")
    t, e = time[order], event[order]
    ut, d = np.unique(t[e == 1], return_counts=True)
    if ut.size == 0:
        return ut, np.array([])
    at_risk = len(t) - np.searchsorted(t, ut, side="left")
    return ut, np.cumprod(1.0 - d / at_risk)


def km_eval(ut: np.ndarray, surv: np.ndarray, q: np.ndarray, left: bool = False):
    """Evaluate a KM step function at q (left=True gives S(q-))."""
    k = np.searchsorted(ut, q, side="left" if left else "right")
    out = np.ones(np.shape(q), dtype=float)
    pos = k > 0
    out[pos] = surv[k[pos] - 1]
    return out


def harrell_c(time: np.ndarray, event: np.ndarray, risk: np.ndarray) -> float:
    """Harrell's C: among pairs (i event, T_i < T_j), share with risk_i > risk_j
    (ties in risk count 1/2)."""
    idx = np.where(event == 1)[0]
    if idx.size == 0:
        return float("nan")
    comp = time[idx][:, None] < time[None, :]
    ri, rj = risk[idx][:, None], risk[None, :]
    denom = comp.sum()
    if denom == 0:
        return float("nan")
    return float(((ri > rj) & comp).sum() + 0.5 * ((ri == rj) & comp).sum()) / float(denom)


_trapz = getattr(np, "trapezoid", None) or np.trapz


def ibs_ipcw(time, event, s_grid, grid, g_ut, g_surv, floor=0.05) -> float:
    """IPCW Brier score integrated (trapezoid) over `grid`, divided by its length.
    s_grid: (n, m) predicted survival at the grid times."""
    n = len(time)
    g_t = np.maximum(km_eval(g_ut, g_surv, grid), floor)                 # G(t)
    g_ti = np.maximum(km_eval(g_ut, g_surv, time, left=True), floor)     # G(T_i-)
    died = (time[:, None] <= grid[None, :]) & (event[:, None] == 1)
    alive = time[:, None] > grid[None, :]
    bs = ((died * (s_grid ** 2) / g_ti[:, None]).sum(axis=0)
          + (alive * (1.0 - s_grid) ** 2).sum(axis=0) / g_t) / n
    return float(_trapz(bs, grid) / (grid[-1] - grid[0]))


def surv_matrix(model, n: int, grid: np.ndarray) -> np.ndarray:
    """(n, m) matrix of predicted survival at the grid times."""
    if isinstance(model, kap.RSFModel):
        return np.array([np.interp(grid, model.grid, model.surv[i]) for i in range(n)])
    return np.column_stack([model.surv_at(np.full(n, g)) for g in grid])


def predictive_metrics(model, time_te, event_te, time_tr, event_tr, n_grid=50) -> Dict[str, float]:
    out = {"c_index": np.nan, "ibs": np.nan, "ibs_km": np.nan,
           "ibs_t_lo": np.nan, "ibs_t_hi": np.nan}
    n = len(time_te)
    ev_tr = time_tr[event_tr == 1]
    if ev_tr.size < 5:
        return out
    t_ref = float(np.median(ev_tr))
    risk = 1.0 - model.surv_at(np.full(n, t_ref))
    out["c_index"] = harrell_c(time_te, event_te, risk)

    t_lo, t_hi = np.quantile(ev_tr, [0.10, 0.90])
    if not t_hi > t_lo:
        return out
    grid = np.linspace(t_lo, t_hi, n_grid)
    g_ut, g_surv = km_survival(time_tr, 1 - event_tr)
    out["ibs"] = ibs_ipcw(time_te, event_te, surv_matrix(model, n, grid), grid, g_ut, g_surv)
    s_ut, s_surv = km_survival(time_tr, event_tr)
    s_km = km_eval(s_ut, s_surv, grid)
    out["ibs_km"] = ibs_ipcw(time_te, event_te, np.tile(s_km, (n, 1)), grid, g_ut, g_surv)
    out["ibs_t_lo"], out["ibs_t_hi"] = float(t_lo), float(t_hi)
    return out


# ------------------------------------------------------------------
# One task = (dataset, split, model)
# ------------------------------------------------------------------

def run_task(name, X, time, event, split, model, single_idx, k, test_frac, pen,
             rsf_grid, rsf_trees, base_seed):
    code = zlib.crc32(name.encode())
    tr, te = base.split_indices(len(X), base_seed, name, split, test_frac)
    seed = int(np.random.SeedSequence([base_seed, code, split, 5])
               .generate_state(1)[0] % (2 ** 31 - 1))
    row = {"dataset": name, "model": model, "split": split, "n_train": len(tr),
           "n_test": len(te), "events_train": int(event[tr].sum()),
           "events_test": int(event[te].sum()), "fit_ok": True,
           "converged": True, "rsf_leaf": np.nan, "error": ""}
    nan_cols = ["X2_A", "G_A", "p_A", "p_G", "min_E", "n_empty", "c_index", "ibs",
                "ibs_km", "ibs_t_lo", "ibs_t_hi"]
    try:
        if model in ("weibull1", "weibull_full"):
            cols = [single_idx] if model == "weibull1" else list(range(X.shape[1]))
            A, B = base.prepare_design(X[tr][:, cols], X[te][:, cols])
            res = base.fit_weibull(A, time[tr], event[tr], pen)
            if not np.all(np.isfinite(res.x)):
                raise RuntimeError("Weibull fit returned non-finite parameters.")
            mdl = kap.WeibullModel(res.x, B)
            row["converged"] = bool(res.success)
        elif model == "rsf":
            mdl, leaf = kap.fit_rsf(X[tr], time[tr], event[tr], X[te], seed,
                                    rsf_grid, rsf_trees, inner_frac=15.0 / 70.0)
            row["rsf_leaf"] = leaf
        else:
            raise ValueError(model)

        u = np.clip(1.0 - mdl.surv_at(time[te]), 0.0, 1.0)
        ev = base.evaluate(u, event[te], k)
        row.update({"X2_A": ev["X2_A"], "G_A": ev["G_A"], "p_A": ev["p_A"],
                    "p_G": ev["p_G"], "min_E": ev["min_E"], "n_empty": ev["n_empty"]})
        row.update(predictive_metrics(mdl, time[te], event[te], time[tr], event[tr]))
    except Exception as exc:
        row["fit_ok"], row["error"] = False, str(exc)[:200]
        row.update({c: np.nan for c in nan_cols})
    return row


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--datasets", nargs="+",
                   default=["metabric", "pbc", "support", "nacd", "flchain"],
                   help="reads <data-dir>/<name>_original.csv")
    p.add_argument("--time-col", type=str, default="time")
    p.add_argument("--event-col", type=str, default="event")
    p.add_argument("--drop-cols", nargs="*", default=[],
                   help="covariates to drop (e.g. identifiers)")
    p.add_argument("--single-covariate", nargs="*", default=[],
                   help="dataset=column pairs (default: age_at_diagnosis for "
                        "metabric, age otherwise)")
    p.add_argument("--splits", type=int, default=1000)
    p.add_argument("--test-frac", type=float, default=0.3)
    p.add_argument("--models", nargs="+", choices=["weibull1", "weibull_full", "rsf"],
                   default=["weibull1", "weibull_full", "rsf"])
    p.add_argument("--n-intervals", type=int, default=10)
    p.add_argument("--penalizer", type=float, default=0.01)
    p.add_argument("--rsf-trees", type=int, default=200)
    p.add_argument("--rsf-grid", nargs="+", type=int, default=[5, 15, 30])
    p.add_argument("--seed", type=int, default=20261004)
    p.add_argument("--jobs", type=int, default=32)
    p.add_argument("--large-n", type=int, default=5000,
                   help="datasets with more subjects than this are run in a second "
                        "phase with --large-jobs workers (random survival forests "
                        "are memory-hungry)")
    p.add_argument("--large-jobs", type=int, default=4,
                   help="workers for the large datasets")
    p.add_argument("--max-runs", type=int, default=None,
                   help="only the first N splits (smoke test)")
    p.add_argument("--output-dir", type=Path, default=Path("outputs/case_study"))
    return p.parse_args()


def main():
    args = parse_args()
    for var in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "NUMEXPR_NUM_THREADS"]:
        os.environ.setdefault(var, "1")
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)

    mapping = {}
    for item in args.single_covariate:
        nm, col = item.split("=", 1)
        mapping[nm.strip()] = col.strip()

    # pre-flight: load every dataset and report ALL problems at once
    data, errors, info = {}, [], []
    for nm in args.datasets:
        path = args.data_dir / f"{nm}_original.csv"
        try:
            cov, X, time, event = load_dataset(path, args.time_col, args.event_col,
                                               args.drop_cols)
            single = base.pick_single_covariate(cov, nm, mapping)
            if single not in cov:
                raise ValueError(f"single covariate {single!r} not in {cov}")
            data[nm] = (cov, X, time, event, single)
            n_test = int(round(args.test_frac * len(X)))
            info.append({"dataset": nm, "n": len(X), "covariates": len(cov),
                         "censoring": round(1 - event.mean(), 3),
                         "events_test(approx)": int(round(event.mean() * n_test)),
                         "single_covariate": single})
        except Exception as exc:
            errors.append(f"{nm} ({path}): {exc}")
    if info:
        print(pd.DataFrame(info).to_string(index=False))
    if errors:
        raise SystemExit("[ERROR] fix the following before running:\n  - "
                         + "\n  - ".join(errors))

    splits = range(args.splits if args.max_runs is None
                   else min(args.splits, args.max_runs))
    cost = {"rsf": 100.0, "weibull_full": 2.0, "weibull1": 1.0}
    try:
        visible = len(os.sched_getaffinity(0))
    except AttributeError:
        visible = os.cpu_count()

    small = [nm for nm in args.datasets if len(data[nm][1]) <= args.large_n]
    large = [nm for nm in args.datasets if len(data[nm][1]) > args.large_n]
    phases = [(small, args.jobs), (large, min(args.jobs, args.large_jobs))]
    phases = [(d, j) for d, j in phases if d]
    path = out / "case_study_runs.csv"
    rows = []

    for ds_list, jobs in phases:
        tasks = [(nm, s, m) for nm in ds_list for s in splits for m in args.models]
        tasks.sort(key=lambda t: -(len(data[t[0]][1]) * cost[t[2]]))
        print(f"[INFO] Phase {ds_list}: {len(tasks)} tasks (dataset, split, model) | "
              f"workers: {jobs} | CPUs visible: {visible}")
        if jobs > visible:
            print("[WARN] more workers than visible CPUs.")
        rows += Parallel(n_jobs=jobs, backend="loky", batch_size=1, verbose=10)(
            delayed(run_task)(nm, data[nm][1], data[nm][2], data[nm][3], s, m,
                              data[nm][0].index(data[nm][4]), args.n_intervals,
                              args.test_frac, args.penalizer, args.rsf_grid,
                              args.rsf_trees, args.seed)
            for nm, s, m in tasks
        )
        pd.DataFrame(rows).to_csv(path, index=False)      # partial save after each phase
        print(f"[INFO] Saved {len(rows)} rows to {path}")

    runs = pd.DataFrame(rows)
    print("[INFO] Runs:", path)
    n_fail = int((~runs["fit_ok"]).sum())
    print(f"[INFO] Failed fits: {n_fail} / {len(runs)}")
    if n_fail:
        print(runs.loc[~runs["fit_ok"], ["dataset", "model", "error"]]
              .drop_duplicates(["dataset", "error"]).head(10).to_string(index=False))
    print("[DONE]")


if __name__ == "__main__":
    main()
