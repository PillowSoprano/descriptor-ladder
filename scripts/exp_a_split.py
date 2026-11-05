"""Idea A, first pass: does changing the B-site unit from the element to the element in its anion
set (adding the three-site block with a similarity prior) lower the error of substitution
responses, for which property, and from which coverage on?"""
from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

import uexp as U

SUBGRIDS = {
    "alphabetical": (['Ag', 'Al', 'As', 'Au', 'B', 'Ba', 'Be', 'Bi', 'Ca', 'Cd', 'Co', 'Cr', 'Cs', 'Cu'],
                     ['Ag', 'Al', 'As', 'Au', 'B', 'Ba', 'Be', 'Bi', 'Ca', 'Cd', 'Co', 'Cr', 'Cs', 'Cu']),
    "3d-rich": (['Ba', 'Sr', 'Ca', 'Mg', 'La', 'Y', 'K', 'Na', 'Rb', 'Cs', 'Pb', 'Bi', 'Cd', 'Zn'],
                ['Sc', 'Ti', 'V', 'Cr', 'Mn', 'Fe', 'Co', 'Ni', 'Cu', 'Zn', 'Al', 'Ga', 'Zr', 'Nb']),
}
PROPS = ("magmom", "heat_of_formation")
COVS = (0.05, 0.1, 0.2, 0.4, 0.6)
SEEDS = 4
KAPPAS = (100.0, 1.0, 0.01, 0.0)


def rf_feats(m):
    F = []
    for s in U.SITES:
        Mx = np.nan_to_num(np.asarray(m.desc[s].matrix(m.levels[s], allow_missing=True), float))
        F.append(Mx[m.idx[s]])
    return np.hstack(F)


def main():
    f = U.load_castelli()
    rows = []
    for gname, (A, B) in SUBGRIDS.items():
        sub = f[f.site_A.isin(A) & f.site_B.isin(B)].reset_index(drop=True)
        t0 = time.time()
        m1 = U.Model(sub, triple=False)
        m3 = U.Model(sub, triple=True)
        Frf = rf_feats(m1)
        print(f"{gname}: n={m1.n} p_pair={m1.p} p_full={m3.p} build {time.time() - t0:.0f}s", flush=True)
        for prop in PROPS:
            y = sub[prop].to_numpy(float)
            for seed in range(SEEDS):
                rng = np.random.default_rng(seed)
                perm = rng.permutation(m1.n)
                nt = m1.n // 4
                test, rest = perm[:nt], perm[nt:]
                pairs = m1.responses(test)
                for cov in COVS:
                    k = int(round(cov * m1.n))
                    tr = rest[:k]
                    rec = dict(grid=gname, prop=prop, seed=seed, cov=cov, n_train=k)
                    rec["elem_prior"] = m1.resp_mae(m1.fit(tr, y, m1.prec()), y, pairs)
                    rec["elem_ridge"] = m1.resp_mae(m1.fit(tr, y, m1.prec(w=0.0)), y, pairs)
                    for kap in KAPPAS:
                        rec[f"split_prior_k{kap:g}"] = m3.resp_mae(m3.fit(tr, y, m3.prec(kappa=kap)), y, pairs)
                    rec["split_ridge_k0"] = m3.resp_mae(m3.fit(tr, y, m3.prec(w=0.0, kappa=0.0)), y, pairs)
                    rf = RandomForestRegressor(n_estimators=300, min_samples_leaf=1, n_jobs=2, random_state=seed)
                    rf.fit(Frf[tr], y[tr])
                    pr = rf.predict(Frf)
                    s_, d_ = pairs
                    rec["rf"] = float(np.mean(np.abs((y[d_] - y[s_]) - (pr[d_] - pr[s_]))))
                    rows.append(rec)
                print(gname, prop, seed, f"{time.time() - t0:.0f}s", flush=True)
    r = pd.DataFrame(rows)
    r.to_csv(os.path.dirname(U.W) + "/reports/experiments/exp_a_split.csv", index=False)
    cols = [c for c in r.columns if c.startswith(("elem", "split", "rf"))]
    med = r.groupby(["grid", "prop", "cov"])[cols].median()
    rel = med.div(med["elem_prior"], axis=0) - 1
    pd.set_option("display.width", 250)
    print((100 * rel).round(1).to_string())
    print(med.round(4).to_string())


if __name__ == "__main__":
    main()
