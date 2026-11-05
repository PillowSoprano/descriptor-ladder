"""Pre-registered Materials Project test (PREREGISTRATION_MP.md).

Values are taken from the Materials Project itself: for each distinct (A, B, X) the polymorph with
the lowest energy above hull; volume per formula unit from its structure; formation energy per atom
from an optional file fetched with fetch_mp_energies.py (DL_MP_ENERGIES).

Random composition holdouts (3 folds x 3 seeds). Tuned ridge, tuned similarity prior and untuned
free effects are solved in Woodbury form (only an n_train x n_train system per penalty), with the
paper's model, constraints and descriptor Laplacian. The linear descriptor basis is the paper's
NodeModel. Scores: MAE of substitution responses with both compositions in the held-out fold.
"""
from __future__ import annotations

import gzip
import json
import os
os.environ.setdefault("DL_REPO", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.environ["DL_REPO"] + "/src")
sys.path.insert(0, os.environ["DL_REPO"] + "/scripts")
os.chdir(os.environ["DL_REPO"])

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy.linalg as sla  # noqa: E402

import run_regularization_baselines as mh  # noqa: E402
from prfield.descriptors import elemental as el  # noqa: E402
from prfield.graph.typed_graph import accepted, build_edges  # noqa: E402
from prfield.models import hybrid  # noqa: E402
from prfield.models.baselines import NodeModel  # noqa: E402
from prfield.schema import SITES  # noqa: E402

OUT = os.environ.get("DL_OUT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/reports/experiments")
LAMS = mh.LAMBDA_GRID
EPS = 1e-8


def load_frame():
    comp = pd.read_csv("reports/mp_perovskite_compositions.csv")
    raw = json.load(gzip.open("data/raw/mp_perovskites/mp_abx3_perovskites.json.gz"))
    vol = {d["material_id"]: d["structure"]["lattice"]["volume"] / (len(d["structure"]["sites"]) / 5.0) for d in raw}
    comp["volume_per_fu"] = comp.material_id.map(vol)
    comp["heat_of_formation"] = np.nan
    path = os.environ.get("DL_MP_ENERGIES", "data/raw/mp_perovskites/mp_formation_energies.csv")
    if path and os.path.exists(path):
        en = pd.read_csv(path).set_index("material_id").formation_energy_per_atom
        comp["heat_of_formation"] = comp.material_id.map(en)
    comp = comp.sort_values(["e_above_hull", "material_id"], kind="stable").drop_duplicates(["A", "B", "X"]).reset_index(drop=True)
    return pd.DataFrame({
        "sample_id": "mp-" + comp.A + "-" + comp.B + "-" + comp.X, "formula": comp.formula,
        "site_A": comp.A, "site_B": comp.B, "site_X": comp.X + "3",
        "site_A_kind": "element", "site_B_kind": "element", "site_X_kind": "anion",
        "prototype_id": "ABX3-perovskite-MP", "energy_functional": "MP", "relaxation_known": True,
        "volume_change_frac": np.nan, "rmsd_init_final": np.nan, "b_x_coordination": np.nan,
        "octahedral_distortion": np.nan, "heat_of_formation": comp.heat_of_formation,
        "volume_per_fu": comp.volume_per_fu, "magnetic_moment": np.nan})


class WoodburyGrid:
    def __init__(self, sub, props):
        self.sub = sub.reset_index(drop=True)
        self.levels = {s: sorted(self.sub[f"site_{s}"].unique().tolist()) for s in SITES}
        self.desc = {s: el.physical_descriptors(self.levels[s], "element" if s in ("A", "B") else "auto")
                     for s in SITES}
        X, slices = hybrid._design_and_slices(self.sub, self.levels)
        P = X.shape[1]
        C = hybrid._constraints(self.levels, slices, P).toarray()
        Q = sla.null_space(C)
        self.G = np.asarray(X @ Q)
        self.n, self.p = self.G.shape
        # ridge: penalty I - u0 u0^T (intercept unpenalised)
        u0 = Q[0].copy()
        self.g0 = self.G @ u0
        self.GGt = self.G @ self.G.T
        # Laplacian: eigendecomposition once
        L = Q.T @ (mh.metric_matrix(self.desc, self.levels, slices, P) @ Q)
        d, U = np.linalg.eigh(L)
        self.d = np.clip(d, 0, None)
        self.GU = self.G @ U
        del L, U, Q
        self.id = {sid: i for i, sid in enumerate(self.sub.sample_id)}
        self.edges, self.edge_df, self.y = {}, {}, {}
        for prop in props:
            e = accepted(build_edges(self.sub, prop, mh.POLICY)).reset_index(drop=True)
            self.edge_df[prop] = e
            self.edges[prop] = (e.src.map(self.id).to_numpy(), e.dst.map(self.id).to_numpy(), e.delta.to_numpy(float))
            self.y[prop] = self.sub[prop].to_numpy(float)

    def predict(self, tr, prop, kind, lam):
        """Posterior mean of every composition's value, fitted on compositions tr."""
        tr = tr[~np.isnan(self.y[prop][tr])]
        y = self.y[prop][tr]
        if kind == "laplacian":
            c = 1.0 / (lam * self.d + EPS)
            A = self.GU[tr]
            K = (A * c) @ A.T + np.eye(len(tr))
            a = sla.solve(K, y, assume_a="pos")
            return self.GU @ (c * (A.T @ a))
        s = 1.0 / (lam + EPS)
        g = self.g0
        K = s * (self.GGt[np.ix_(tr, tr)] - np.outer(g[tr], g[tr])) + (1.0 / EPS) * np.outer(g[tr], g[tr]) + np.eye(len(tr))
        a = sla.solve(K, y, assume_a="pos")
        return s * (self.GGt[:, tr] @ a - g * (g[tr] @ a)) + (1.0 / EPS) * g * (g[tr] @ a)

    def mae(self, f, prop, mask):
        s, d, delta = self.edges[prop]
        keep = mask[s] & mask[d]
        if not keep.any():
            return np.nan, 0
        return float(np.mean(np.abs(delta[keep] - (f[d[keep]] - f[s[keep]])))), int(keep.sum())

    def tuned(self, tr, prop, kind, seed):
        tr = tr[~np.isnan(self.y[prop][tr])]
        rng = np.random.default_rng(100_000 + 100 * seed)
        loss = np.zeros(len(LAMS)); nf = 0
        for _ in range(3):
            perm = rng.permutation(len(tr)); k = int(round(2 / 3 * len(tr)))
            itr, ival = tr[perm[:k]], tr[perm[k:]]
            m = np.zeros(self.n, bool); m[ival] = True
            s, d, _ = self.edges[prop]
            if not (m[s] & m[d]).any():
                continue
            for i, lam in enumerate(LAMS):
                loss[i] += self.mae(self.predict(itr, prop, kind, lam), prop, m)[0]
            nf += 1
        lam = LAMS[int(np.argmin(loss))] if nf else LAMS[0]
        return self.predict(tr, prop, kind, lam), lam

    def basis(self, tr, prop):
        train = self.sub.iloc[tr].dropna(subset=[prop])
        model = NodeModel(self.desc, prop, interactions=True).fit(train)
        return np.asarray(model.predict_node(self.sub), float)


def main():
    os.makedirs(OUT, exist_ok=True)
    frame = load_frame()
    props = ["volume_per_fu"] + (["heat_of_formation"] if frame.heat_of_formation.notna().any() else [])
    print("properties:", props, "compositions:", len(frame), flush=True)
    subsets = {"oxides": frame[frame.site_X == "O3"], "all": frame}
    rows = []
    t0 = time.time()
    for name, sub in subsets.items():
        g = WoodburyGrid(sub, props)
        print(f"{name}: n={g.n} p={g.p} grid {[len(g.levels[s]) for s in SITES]} set-up {time.time() - t0:.0f}s", flush=True)
        for seed in (0, 1, 2):
            folds = np.array_split(np.random.default_rng(seed).permutation(g.n), 3)
            for fi, test in enumerate(folds):
                mask = np.zeros(g.n, bool); mask[test] = True
                tr = np.flatnonzero(~mask)
                for prop in props:
                    rec = {"subset": name, "seed": seed, "fold": fi, "property": prop, "n_train": len(tr)}
                    for kind in ("ridge", "laplacian"):
                        f, lam = g.tuned(tr, prop, kind, seed)
                        rec[f"mae_{kind}"], rec["n_test"] = g.mae(f, prop, mask)
                        rec[f"lam_{kind}"] = lam
                    rec["mae_minnorm"] = g.mae(g.predict(tr, prop, "ridge", 0.0), prop, mask)[0]
                    try:
                        rec["mae_basis"] = g.mae(g.basis(tr, prop), prop, mask)[0]
                    except Exception as exc:  # missing descriptors for some element
                        rec["mae_basis"] = np.nan
                        rec["basis_error"] = type(exc).__name__ + ": " + str(exc)[:120]
                    rows.append(rec)
                print(f"{name} seed {seed} fold {fi} done {time.time() - t0:.0f}s", flush=True)
                pd.DataFrame(rows).to_csv(f"{OUT}/mp_test.csv", index=False)
    print("all done")


if __name__ == "__main__":
    main()
