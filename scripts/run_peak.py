"""Does choosing compositions by the rule lower the interpolation peak? Dense budgets around n = p on
the seven Castelli subgrids (p = 358); untuned free effects (minimum norm) and the tuned ridge,
scored on the fixed test set of run_design.py."""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

import engine as E  # noqa: E402
import run_design as RD  # noqa: E402

NP = (0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.5, 1.8)
STRATS = ("random", "balanced", "maximin", "vopt_ridge", "vopt_prior")


def run(pi, seed):
    frame, plist, core = RD.panels("castelli")
    panel, a, b = plist[pi]
    sub = frame[frame.site_A.isin(a) & frame.site_B.isin(b)].reset_index(drop=True)
    g = E.Grid(sub, RD.PROPS); M = g.target_matrix()
    rng = np.random.default_rng(1000 * pi + seed)
    test = rng.choice(g.n, size=int(round(RD.TEST_FRAC * g.n)), replace=False)
    mask = np.zeros(g.n, bool); mask[test] = True; pool = np.flatnonzero(~mask)
    rows = []
    for s in STRATS:
        srng = np.random.default_rng(10_000 * pi + 100 * seed + RD.STRATEGIES.index(s))
        order = RD.orders(g, pool, s, srng, M, core, 0.1, 1e-3)
        for r in NP:
            n_b = int(round(r * 358))
            tr = np.asarray(order[:n_b])
            for prop in RD.PROPS:
                th = g.fit(tr, prop, "minnorm", 0.0)
                rec = {"panel": panel, "seed": seed, "strategy": s, "n_over_p": r, "property": prop,
                       "mae_minnorm": g.response_mae(th, prop, mask)[0]}
                th, lam = g.tuned_fit(tr, prop, "ridge", seed)
                rec["mae_ridge"] = g.response_mae(th, prop, mask)[0]
                rows.append(rec)
    return rows


def main():
    out = Parallel(n_jobs=2)(delayed(run)(pi, s) for pi in range(7) for s in (0, 1, 2))
    pd.DataFrame([r for rows in out for r in rows]).to_csv(f"{RD.OUT}/peak_dense.csv", index=False)
    print("all done")


if __name__ == "__main__":
    main()
