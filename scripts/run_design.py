"""Which compositions to compute next: design strategies on complete-grid subgrids.

For each subgrid and seed a fixed test set (25% of compositions) is excluded from every strategy.
Each strategy orders the remaining pool without reading any property value; budgets are prefixes
of that order. At each budget the tuned ridge, the tuned similarity prior and the untuned
minimum-norm free effects are fitted and scored on substitution responses whose two compositions
are both in the test set.

Usage: DL_REPO=... python3 -I run_design.py --grid emery --panels 0 1 2 --seeds 0 1 2 --jobs 2
"""
from __future__ import annotations

import argparse
import os
os.environ.setdefault("DL_REPO", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(os.environ["DL_REPO"])

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

import engine as E  # noqa: E402

OUT = os.environ.get("DL_OUT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/reports/experiments")
BUDGETS = (0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.60)
TEST_FRAC = 0.25
PROPS = ("heat_of_formation", "volume_per_fu")
STRATEGIES = ("random", "valence_first", "core", "balanced", "maximin",
              "vopt_ridge", "vopt_shuffled", "vopt_prior")
ANION_CHARGE = {"O3": 6, "O2N": 7, "ON2": 8, "N3": 9, "O2F": 5, "OFN": 6, "O2S": 6}


def panels(grid_name):
    if grid_name == "emery":
        import run_emery_replication as er
        from emery_grid import load_emery_grid
        frame = load_emery_grid()
        return frame, er.subgrids(frame), {"A": 16, "B": 16}
    import run_regularization_baselines as mh
    frame = pd.read_parquet("data/interim/castelli_raw.parquet").copy()
    return frame, mh.panel_definitions(frame), {"A": 6, "B": 6}


def orders(g, pool, strategy, rng, M, core_size, lam_design, eps):
    n_max = int(round(max(BUDGETS) * g.n))
    if strategy == "random":
        return rng.permutation(pool)
    if strategy == "valence_first":
        return g.valence_first_order(pool, rng, ANION_CHARGE)
    if strategy == "core":
        return g.core_order(pool, rng, core_size)
    if strategy == "balanced":
        return g.balanced_order(pool, rng)
    if strategy == "maximin":
        return g.maximin_order(pool, rng)
    kind = {"vopt_ridge": "ridge", "vopt_shuffled": "shuffled", "vopt_prior": "laplacian"}[strategy]
    prec = lam_design * g.pen[kind] + eps * np.eye(g.p)
    return g.vopt_order(pool, prec, M, n_max, rng=rng)


def run_one(grid_name, pi, seed, lam_design, eps, tag):
    path = f"{OUT}/{tag}_{grid_name}_p{pi}_s{seed}.csv"
    if os.path.exists(path):
        return path
    frame, plist, core_size = panels(grid_name)
    panel, a, b = plist[pi]
    sub = frame[frame.site_A.isin(a) & frame.site_B.isin(b)].reset_index(drop=True)
    t0 = time.time()
    g = E.Grid(sub, PROPS)
    M = g.target_matrix()
    rng = np.random.default_rng(1000 * pi + seed)
    test = rng.choice(g.n, size=int(round(TEST_FRAC * g.n)), replace=False)
    test_mask = np.zeros(g.n, bool); test_mask[test] = True
    pool = np.flatnonzero(~test_mask)
    rows = []
    for strategy in STRATEGIES:
        srng = np.random.default_rng(10_000 * pi + 100 * seed + STRATEGIES.index(strategy))
        ts = time.time()
        order = orders(g, pool, strategy, srng, M, core_size, lam_design, eps)
        t_order = time.time() - ts
        for budget in BUDGETS:
            n_b = int(round(budget * g.n))
            train = np.asarray(order[:n_b])
            for prop in PROPS:
                rec = {"grid": grid_name, "panel": panel, "seed": seed, "strategy": strategy,
                       "coverage": budget, "n_computed": n_b, "property": prop,
                       "order_seconds": t_order}
                for kind in ("ridge", "laplacian"):
                    th, lam = g.tuned_fit(train, prop, kind, seed)
                    rec[f"mae_{kind}"], rec["n_test"] = g.response_mae(th, prop, test_mask)
                    rec[f"lam_{kind}"] = lam
                th = g.fit(train, prop, "minnorm", 0.0)
                rec["mae_minnorm"] = g.response_mae(th, prop, test_mask)[0]
                th = g.fit(train, prop, "laplacian", 0.1)
                rec["mae_lap_fixed"] = g.response_mae(th, prop, test_mask)[0]
                rows.append(rec)
        print(f"{grid_name} {panel} s{seed} {strategy} done {time.time() - t0:.0f}s", flush=True)
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", default="emery")
    ap.add_argument("--panels", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--lam-design", type=float, default=0.1)
    ap.add_argument("--eps", type=float, default=1e-3)
    ap.add_argument("--tag", default="main")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    tasks = [(args.grid, pi, s, args.lam_design, args.eps, args.tag) for pi in args.panels for s in args.seeds]
    Parallel(n_jobs=args.jobs, verbose=0)(delayed(run_one)(*t) for t in tasks)


if __name__ == "__main__":
    main()
