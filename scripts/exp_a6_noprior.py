"""Ion split without the linking prior (ridge only on the ion deviations), 3d subgrid and the seven
paper subgrids; and the sign count of the all-ion change on the seven subgrids."""
import sys
import numpy as np, pandas as pd
import uexp as U
from exp_a2_ion import ion_block
from exp_a_split import SUBGRIDS
sys.path.insert(0, U.REPO + "/scripts")
import run_regularization_baselines as mh
f = U.load_castelli(); rows = []
panels = [("3d-rich",) + SUBGRIDS["3d-rich"]] + list(mh.panel_definitions(f))
for gname, A, B in panels:
    sub = f[f.site_A.isin(A) & f.site_B.isin(B)].reset_index(drop=True)
    m = U.Model(sub, triple=False); Xb, Lb, oxl, ox = ion_block(m, sub); pb = Xb.shape[1]
    P0 = 1e-3 * m.Iq + 0.1 * m.Lq; Gx = np.hstack([m.G, Xb])
    for prop in ("magmom", "heat_of_formation"):
        y = sub[prop].to_numpy(float)
        for seed in range(3):
            rng = np.random.default_rng(seed); perm = rng.permutation(m.n)
            test, rest = perm[: m.n // 4], perm[m.n // 4:]; s_, d_ = m.responses(test); dy = y[d_] - y[s_]
            for cov in (0.05, 0.1, 0.2, 0.4, 0.6):
                tr = rest[: int(round(cov * m.n))]
                e0 = float(np.mean(np.abs(dy - (m.G[d_] - m.G[s_]) @ m.fit(tr, y, P0))))
                rec = dict(grid=gname, prop=prop, seed=seed, cov=cov, err_elem=e0)
                for nm, Pb in (("ridge_only", 0.01 * np.eye(pb)), ("ridge_only_strong", 1.0 * np.eye(pb))):
                    Pf = np.block([[P0, np.zeros((m.p, pb))], [np.zeros((pb, m.p)), Pb]]); Gt = Gx[tr]
                    th = np.linalg.solve(Gt.T @ Gt + Pf, Gt.T @ y[tr])
                    rec[nm] = float(np.mean(np.abs(dy - (Gx[d_] - Gx[s_]) @ th)))
                rows.append(rec)
r = pd.DataFrame(rows); r.to_csv(os.path.dirname(U.W) + "/reports/experiments/exp_a6_noprior.csv", index=False)
pd.set_option("display.width", 200)
med = r.groupby(["prop", "grid", "cov"])[["err_elem", "ridge_only", "ridge_only_strong"]].median()
rel = (100 * (med.div(med.err_elem, axis=0) - 1)).round(1)
print(rel.xs("3d-rich", level="grid").to_string())
a5 = pd.read_csv(os.path.dirname(U.W) + "/reports/experiments/exp_a5_ion_thr.csv"); a5 = a5[a5.grid != "3d-rich"]
mm = a5.groupby(["prop", "grid", "cov"])[["err_elem", "err_ion"]].median()
ch = 100 * (mm.err_ion / mm.err_elem - 1)
print("seven subgrids: cells", len(ch), "positive", int((ch > 0).sum()), "range", round(ch.min(), 1), round(ch.max(), 1))
print(ch.groupby("prop").apply(lambda s: (int((s > 0).sum()), len(s))))
