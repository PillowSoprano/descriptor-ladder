"""Discovery replay on the complete Emery-Wolverton ABO3 grid (zero new calculations).

Each strategy of the selection comparison orders all 5,329 compositions without reading a property
value (random, charge-balanced first, dense core, design-only rule, descriptor-aware rule; the same
code and settings as run_design.py, here on the full grid and started from nothing). The orders are
then scored against the grid's own stability labels: a composition is stable if its distance to
the convex hull is below 25 meV per atom (Emery & Wolverton 2017, 393 of 5,329).

Reported: number of calculations needed to find the first k stable compositions, the acceleration
factor AF(k) = calculations of random selection / calculations of the strategy (Rohr et al. 2020),
and the share of stable compositions found within fixed budgets.
"""
from __future__ import annotations

import os
import sys
import time

W = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, W)
os.environ.setdefault("DL_REPO", os.path.dirname(W))
sys.path.insert(0, os.environ["DL_REPO"] + "/scripts")
os.chdir(os.environ["DL_REPO"])

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import engine as E  # noqa: E402
from emery_grid import load_emery_grid  # noqa: E402

ANION_CHARGE = {"O3": 6}
KS = (10, 25, 50, 100, 200)
BUDGETS = (250, 500, 1000, 2000)
N_RULE = 2500
LAM, EPS = 0.1, 1e-3


class _Tee:
    """Copy standard output to ew_discovery_log.txt, which the Supporting Information table reads."""

    def __init__(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.file, self.stdout = open(path, "w"), sys.stdout

    def write(self, text):
        self.stdout.write(text); self.file.write(text)

    def flush(self):
        self.stdout.flush(); self.file.flush()


def main():
    sys.stdout = _Tee(os.path.dirname(W) + "/reports/experiments/ew_discovery_log.txt")
    t0 = time.time()
    frame = load_emery_grid()
    raw = pd.read_csv("data/raw/emery_wolverton/abo3_perovskites.csv")
    stab = pd.to_numeric(raw["Stability [eV/atom]"], errors="coerce").to_numpy()
    g = E.Grid(frame, props=("heat_of_formation",))
    assert (g.sub.sample_id.to_numpy() == ("ew-" + raw.A + "-" + raw.B).to_numpy()).all()
    stable = np.nan_to_num(stab, nan=np.inf) < 0.025
    print(f"grid n={g.n} p={g.p}, stable {int(stable.sum())}; set-up {time.time() - t0:.0f}s", flush=True)
    pool = np.arange(g.n)
    M = g.target_matrix()
    core = {"A": int(round(73 * 16 / 37)), "B": int(round(73 * 16 / 37))}
    orders = []
    for s in range(20):
        rng = np.random.default_rng(1000 + s)
        orders.append(("random", s, rng.permutation(pool)))
        orders.append(("charge-balanced first", s, g.valence_first_order(pool, np.random.default_rng(2000 + s), ANION_CHARGE)))
        if s < 10:
            orders.append(("dense core", s, g.core_order(pool, np.random.default_rng(3000 + s), core)))
    for kind, name in (("ridge", "design-only rule"), ("laplacian", "descriptor-aware rule")):
        prec = LAM * g.pen[kind] + EPS * np.eye(g.p)
        for s in range(2):
            ts = time.time()
            o = g.vopt_order(pool, prec, M, N_RULE, rng=np.random.default_rng(4000 + s))
            orders.append((name, s, o))
            print(f"{name} seed {s}: {time.time() - ts:.0f}s", flush=True)
    rows = []
    for name, s, o in orders:
        hits = np.cumsum(stable[o])
        rec = {"strategy": name, "seed": s, "n_ordered": len(o)}
        for k in KS:
            idx = np.searchsorted(hits, k)
            rec[f"calcs_to_{k}"] = int(idx + 1) if idx < len(hits) else np.nan
        for b in BUDGETS:
            rec[f"found_at_{b}"] = int(hits[b - 1]) if b <= len(hits) else np.nan
        rows.append(rec)
    r = pd.DataFrame(rows)
    r.to_csv(os.path.dirname(W) + "/reports/experiments/ew_discovery_runs.csv", index=False)
    med = r.groupby("strategy").median(numeric_only=True).drop(columns=["seed", "n_ordered"])
    base = med.loc["random"]
    for k in KS:
        med[f"AF_{k}"] = base[f"calcs_to_{k}"] / med[f"calcs_to_{k}"]
    med.to_csv(os.path.dirname(W) + "/reports/experiments/ew_discovery_summary.csv")
    print(med.round(2).to_string(), flush=True)
    print(f"done {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
