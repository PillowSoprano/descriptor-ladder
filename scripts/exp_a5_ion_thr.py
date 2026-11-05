"""Ion units on the seven Castelli subgrids of the paper and on a subgrid of common A-site cations
and 3d metals: element unit, ion unit for every B element, and ion unit for the elements whose
split raises the marginal likelihood of the training data (one element at a time)."""
from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

import uexp as U
from exp_a2_ion import ion_block
from exp_a3_evidence import log_ev
from exp_a_split import SUBGRIDS, rf_feats

sys.path.insert(0, U.REPO + "/scripts")
import run_regularization_baselines as mh  # noqa: E402

COVS = (0.05, 0.1, 0.2, 0.4, 0.6)
KAP, WL = 0.01, 0.1
SEEDS = 3
THRS = (0.0, 2.0, 5.0, 10.0)


def main():
    f = U.load_castelli()
    panels = [(n, a, b) for n, a, b in mh.panel_definitions(f)] + [("3d-rich",) + SUBGRIDS["3d-rich"]]
    rows = []
    t0 = time.time()
    for gname, A, B in panels:
        sub = f[f.site_A.isin(A) & f.site_B.isin(B)].reset_index(drop=True)
        m = U.Model(sub, triple=False)
        Xb, Lb, oxl, ox = ion_block(m, sub)
        no, nb = len(oxl), m.size["B"]
        P0 = 1e-3 * m.Iq + WL * m.Lq
        Pb_full = KAP * np.eye(nb * no) + WL * Lb
        Frf = rf_feats(m); Frf_ion = np.hstack([Frf, ox[:, None]])
        for prop in ("magmom", "heat_of_formation"):
            y = sub[prop].to_numpy(float)
            for seed in range(SEEDS):
                rng = np.random.default_rng(seed)
                perm = rng.permutation(m.n)
                test, rest = perm[: m.n // 4], perm[m.n // 4:]
                s_, d_ = m.responses(test)
                dy = y[d_] - y[s_]
                for cov in COVS:
                    tr = rest[: int(round(cov * m.n))]
                    yt = y[tr] - y[tr].mean()

                    def fit(cols):
                        Gx = np.hstack([m.G, Xb[:, cols]])
                        Pf = np.block([[P0, np.zeros((m.p, len(cols)))],
                                       [np.zeros((len(cols), m.p)), Pb_full[np.ix_(cols, cols)]]])
                        Gt = Gx[tr]
                        th = np.linalg.solve(Gt.T @ Gt + Pf, Gt.T @ y[tr])
                        return float(np.mean(np.abs(dy - (Gx[d_] - Gx[s_]) @ th))), Gt, Pf

                    e0, Gt0, _ = fit(np.array([], int))
                    ev0 = log_ev(Gt0, yt, P0)
                    e1 = fit(np.arange(nb * no))[0]
                    dl = np.empty(nb)
                    for bi in range(nb):
                        cols = np.arange(bi * no, (bi + 1) * no)
                        _, Gtb, Pfb = fit(cols)
                        dl[bi] = log_ev(Gtb, yt, Pfb) - ev0
                    rec = dict(grid=gname, prop=prop, seed=seed, cov=cov, err_elem=e0, err_ion=e1)
                    for thr in THRS:
                        split = [b for b in range(nb) if dl[b] > thr]
                        rec[f"err_evid{thr:g}"] = fit(np.concatenate([np.arange(b * no, (b + 1) * no) for b in split]))[0] if split else e0
                        rec[f"n_split{thr:g}"] = len(split)
                        rec[f"split{thr:g}"] = " ".join(m.levels["B"][b] for b in split)
                    if False:
                        for nm, F in (("rf", Frf), ("rf_ion", Frf_ion)):
                            pr = RandomForestRegressor(n_estimators=200, n_jobs=2, random_state=seed).fit(F[tr], y[tr]).predict(F)
                            rec[nm] = float(np.mean(np.abs(dy - (pr[d_] - pr[s_]))))
                    rows.append(rec)
                print(gname, prop, seed, f"{time.time() - t0:.0f}s", flush=True)
        pd.DataFrame(rows).to_csv(os.path.dirname(U.W) + "/reports/experiments/exp_a5_ion_thr.csv", index=False)
    r = pd.DataFrame(rows)
    r.to_csv(os.path.dirname(U.W) + "/reports/experiments/exp_a5_ion_thr.csv", index=False)
    pd.set_option("display.width", 220)
    cols = ["err_elem", "err_ion"] + [f"err_evid{t:g}" for t in THRS]
    med = r.groupby(["prop", "grid", "cov"])[cols].median()
    rel = 100 * (med.div(med.err_elem, axis=0) - 1)
    print(rel.round(1).to_string())
    r["is3d"] = r.grid == "3d-rich"
    agg = r.groupby(["prop", "is3d", "cov"])[cols].median()
    print((100 * (agg.div(agg.err_elem, axis=0) - 1)).round(1).to_string())


if __name__ == "__main__":
    main()
