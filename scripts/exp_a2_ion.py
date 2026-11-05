"""Idea A, second pass: split the B-site unit by oxidation state (the ion), not by anion set.

The B-site oxidation state follows from the anion-set charge and the A-site cation:
ox_B = q_X - q_A. On top of the element-unit pair model with the similarity prior we add a block
delta[b, ox] (the ion's deviation from its element), with prior precision kappa*I + w*(L_B (x) I +
I (x) L_ox), L_ox a chain over oxidation states. kappa -> inf keeps the element as the unit.
Per element, the posterior size of delta[b, .] relative to its prior says which elements the data
want split.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from pymatgen.core.periodic_table import Element
from sklearn.ensemble import RandomForestRegressor

import uexp as U
from exp_a_split import SUBGRIDS, rf_feats
from exp_b_forecast import XCHG

COVS = (0.05, 0.1, 0.2, 0.4, 0.6)
KAPPAS = (1.0, 0.1, 0.01)


def qa(e):
    s = [q for q in Element(e).common_oxidation_states if q > 0]
    return min(s) if s else 1


def ion_block(m, sub):
    ox = np.array([XCHG[x] - qa(a) for a, x in zip(sub.site_A, sub.site_X)])
    oxl = sorted(set(ox))
    oi = np.array([oxl.index(v) for v in ox])
    nb, no = m.size["B"], len(oxl)
    Xb = np.zeros((m.n, nb * no))
    Xb[np.arange(m.n), m.idx["B"] * no + oi] = 1
    Lox = np.zeros((no, no))
    for i in range(no - 1):
        Lox[i, i] += 1; Lox[i + 1, i + 1] += 1; Lox[i, i + 1] -= 1; Lox[i + 1, i] -= 1
    Lb = np.kron(m.lap["B"], np.eye(no)) + np.kron(np.eye(nb), Lox)
    return Xb, Lb, oxl, ox


def main():
    f = U.load_castelli()
    rows, split_rows = [], []
    for gname, (A, B) in SUBGRIDS.items():
        sub = f[f.site_A.isin(A) & f.site_B.isin(B)].reset_index(drop=True)
        m = U.Model(sub, triple=False)
        Xb, Lb, oxl, ox = ion_block(m, sub)
        Gx = np.hstack([m.G, Xb]); pb = Xb.shape[1]
        Frf = rf_feats(m)
        Frf_ion = np.hstack([Frf, ox[:, None]])
        print(gname, "ox states", oxl, "ion block", pb, flush=True)
        for prop in ("magmom", "heat_of_formation"):
            y = sub[prop].to_numpy(float)
            for seed in range(4):
                rng = np.random.default_rng(seed)
                perm = rng.permutation(m.n)
                test, rest = perm[: m.n // 4], perm[m.n // 4:]
                s_, d_ = m.responses(test)
                dy = y[d_] - y[s_]
                for cov in COVS:
                    tr = rest[: int(round(cov * m.n))]
                    rec = dict(grid=gname, prop=prop, seed=seed, cov=cov)
                    P0 = 1e-3 * m.Iq + 0.1 * m.Lq
                    th = m.fit(tr, y, P0)
                    rec["elem_prior"] = float(np.mean(np.abs(dy - (m.G[d_] - m.G[s_]) @ th)))
                    for kap in KAPPAS:
                        Pb = kap * np.eye(pb) + 0.1 * Lb
                        Pfull = np.block([[P0, np.zeros((m.p, pb))], [np.zeros((pb, m.p)), Pb]])
                        Gt = Gx[tr]
                        thx = np.linalg.solve(Gt.T @ Gt + Pfull, Gt.T @ y[tr])
                        rec[f"ion_k{kap:g}"] = float(np.mean(np.abs(dy - (Gx[d_] - Gx[s_]) @ thx)))
                        if kap == 0.01 and cov in (0.2, 0.6) and seed == 0:
                            dl = thx[m.p:].reshape(m.size["B"], len(oxl))
                            for bi, b in enumerate(m.levels["B"]):
                                split_rows.append(dict(grid=gname, prop=prop, cov=cov, B=b,
                                                       ion_spread=float(np.ptp(dl[bi][np.isin(np.arange(len(oxl)), np.unique(np.array([oxl.index(v) for v in ox])[m.idx['B'] == bi]))]))))
                    for nm, F in (("rf", Frf), ("rf_ion", Frf_ion)):
                        rf = RandomForestRegressor(n_estimators=200, n_jobs=2, random_state=seed).fit(F[tr], y[tr])
                        pr = rf.predict(F)
                        rec[nm] = float(np.mean(np.abs(dy - (pr[d_] - pr[s_]))))
                    rows.append(rec)
                print(gname, prop, seed, flush=True)
    r = pd.DataFrame(rows)
    r.to_csv(os.path.dirname(U.W) + "/reports/experiments/exp_a2_ion.csv", index=False)
    pd.DataFrame(split_rows).to_csv(os.path.dirname(U.W) + "/reports/experiments/exp_a2_ion_split.csv", index=False)
    cols = ["elem_prior"] + [f"ion_k{k:g}" for k in KAPPAS] + ["rf", "rf_ion"]
    med = r.groupby(["grid", "prop", "cov"])[cols].median()
    pd.set_option("display.width", 220)
    print((100 * (med.div(med["elem_prior"], axis=0) - 1)).round(1).to_string())
    print(med.round(4).to_string())
    sp = pd.DataFrame(split_rows)
    print(sp[sp.prop == "magmom"].sort_values(["grid", "cov", "ion_spread"], ascending=[True, True, False]).groupby(["grid", "cov"]).head(6).round(3).to_string())


if __name__ == "__main__":
    main()
