"""Idea A, third pass: let the training data decide the unit.

For each B element, compare the marginal likelihood (noise variance profiled out) of the
element-unit model with that of the model whose B unit is split by oxidation state for that element
only. Elements with a positive log-evidence difference are split. The resulting unit set is
compared with always-element and always-ion on held-out responses, across coverages.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import uexp as U
from exp_a_split import SUBGRIDS
from exp_a2_ion import ion_block

COVS = (0.05, 0.1, 0.2, 0.4, 0.6)
KAP, WL = 0.01, 0.1


def log_ev(G, y, Lam):
    n = len(y)
    A = Lam + G.T @ G
    ca = np.linalg.cholesky(A); cl = np.linalg.cholesky(Lam)
    ld = 2 * (np.log(np.diag(ca)).sum() - np.log(np.diag(cl)).sum())
    b = G.T @ y
    quad = y @ y - b @ np.linalg.solve(A, b)
    s2 = quad / n
    return -0.5 * (n * np.log(2 * np.pi * s2) + ld + n)


def main():
    f = U.load_castelli()
    rows, unit_rows = [], []
    for gname, (A, B) in SUBGRIDS.items():
        sub = f[f.site_A.isin(A) & f.site_B.isin(B)].reset_index(drop=True)
        m = U.Model(sub, triple=False)
        Xb, Lb, oxl, ox = ion_block(m, sub)
        no = len(oxl); nb = m.size["B"]
        P0 = 1e-3 * m.Iq + WL * m.Lq
        Pb_full = KAP * np.eye(nb * no) + WL * Lb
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
                    yt = y[tr] - y[tr].mean()

                    def fit_err(cols):
                        Gx = np.hstack([m.G, Xb[:, cols]])
                        Pb = Pb_full[np.ix_(cols, cols)]
                        Pf = np.block([[P0, np.zeros((m.p, len(cols)))], [np.zeros((len(cols), m.p)), Pb]])
                        Gt = Gx[tr]
                        th = np.linalg.solve(Gt.T @ Gt + Pf, Gt.T @ y[tr])
                        return float(np.mean(np.abs(dy - (Gx[d_] - Gx[s_]) @ th))), Gt, Pf

                    e_elem, Gt0, _ = fit_err(np.array([], int))
                    ev0 = log_ev(Gt0, yt, P0)
                    allc = np.arange(nb * no)
                    e_ion, Gt1, Pf1 = fit_err(allc)
                    ev_all = log_ev(Gt1, yt, Pf1)
                    split = []
                    for bi in range(nb):
                        cols = np.arange(bi * no, (bi + 1) * no)
                        _, Gtb, Pfb = fit_err(cols)
                        if log_ev(Gtb, yt, Pfb) > ev0:
                            split.append(bi)
                    cols = np.concatenate([np.arange(b * no, (b + 1) * no) for b in split]) if split else np.array([], int)
                    e_sel = fit_err(cols)[0] if split else e_elem
                    rows.append(dict(grid=gname, prop=prop, seed=seed, cov=cov, err_elem=e_elem, err_ion=e_ion,
                                     err_evidence_units=e_sel, n_split=len(split),
                                     evidence_prefers_all_ion=bool(ev_all > ev0), ion_lower_test=bool(e_ion < e_elem)))
                    unit_rows.append(dict(grid=gname, prop=prop, seed=seed, cov=cov,
                                          split=" ".join(m.levels["B"][b] for b in split)))
                print(gname, prop, seed, flush=True)
    r = pd.DataFrame(rows)
    r.to_csv(os.path.dirname(U.W) + "/reports/experiments/exp_a3_evidence.csv", index=False)
    pd.DataFrame(unit_rows).to_csv(os.path.dirname(U.W) + "/reports/experiments/exp_a3_units.csv", index=False)
    pd.set_option("display.width", 220)
    g = r.groupby(["grid", "prop", "cov"])
    out = g[["err_elem", "err_ion", "err_evidence_units", "n_split"]].median()
    out["agree_all_ion"] = g.apply(lambda d: np.mean(d.evidence_prefers_all_ion == d.ion_lower_test))
    out["sel_vs_elem_%"] = 100 * (out.err_evidence_units / out.err_elem - 1)
    out["ion_vs_elem_%"] = 100 * (out.err_ion / out.err_elem - 1)
    print(out.round(3).to_string())
    u = pd.DataFrame(unit_rows)
    print(u[u.seed == 0].to_string())


if __name__ == "__main__":
    main()
