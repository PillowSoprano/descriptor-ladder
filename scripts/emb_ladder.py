"""Learned element embeddings on the descriptor ladder (PREREGISTRATION_EMBEDDINGS.md).

R1  nine full-grid block holdouts on the Castelli grid: free effects, the similarity prior from each
    vector set, the linear basis on each set (kernel form at full rank, design form otherwise) and on
    its first ten principal components.
R2  coverage sweep on the seven 14x14x7 subgrids: tuned prior from each set against the tuned ridge.
R3  leave-one-element-out maps from vectors to the exact main effects of the full grid.

Usage: DL_REPO=... python3 -I emb_ladder.py --part r1|r2|r3
"""
from __future__ import annotations

import argparse
import os
import sys
import time

W = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, W)
os.environ.setdefault("DL_REPO", os.path.dirname(W))
sys.path.insert(0, os.environ["DL_REPO"] + "/src")
sys.path.insert(0, os.environ["DL_REPO"] + "/scripts")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy.linalg as sla  # noqa: E402

import emb_load as EL  # noqa: E402
import engine as E  # noqa: E402
from prfield.descriptors import elemental as el  # noqa: E402
from prfield.schema import SITES  # noqa: E402

OUT = os.path.dirname(W) + "/reports/experiments"
PROPS = ("heat_of_formation", "volume_per_fu")
SETS = ["descr10"] + list(EL.SETS)          # random200 is the control
FULLRANK = {"chgnet", "mace_mp0", "orb_v2", "sevennet", "mat2vec", "skipatom", "random200"}


def raw_matrix(name, site, labels):
    if name == "descr10":
        b = el.physical_descriptors(labels, "element" if site in ("A", "B") else "auto")
        return np.nan_to_num(np.asarray(b.matrix(labels, allow_missing=True), float))
    return EL.site_matrix(name, labels)


def standardise(M, rows=None):
    rows = np.arange(len(M)) if rows is None else rows
    mu, sd = M[rows].mean(0), M[rows].std(0)
    keep = sd > 1e-12
    return (M[:, keep] - mu[keep]) / sd[keep]


def pca(Z, k):
    U, s, Vt = np.linalg.svd(Z - Z.mean(0), full_matrices=False)
    k = min(k, int((s > 1e-8 * s.max()).sum()))
    P = (Z - Z.mean(0)) @ Vt[:k].T
    return P / P.std(0)


def knn_laplacian(Z, k=3):
    D = ((Z[:, None, :] - Z[None, :, :]) ** 2).sum(-1); n = len(Z); Wm = np.zeros((n, n))
    for i in range(n):
        for j in np.argsort(D[i])[1:min(k, n - 1) + 1]:
            Wm[i, j] = Wm[j, i] = 1.0
    return np.diag(Wm.sum(1)) - Wm


def P_from_blocks(g, site_mats, pair_fn):
    """Assemble a P-space penalty from per-site matrices and a rule for pair blocks, project to Q."""
    P = g.Q.shape[0]; M = np.zeros((P, P))
    for s in SITES:
        M[g.slices[s], g.slices[s]] = site_mats[s]
    for p in ("AB", "AX", "BX"):
        M[g.slices[p], g.slices[p]] = pair_fn(site_mats[p[0]], site_mats[p[1]])
    return g.Q.T @ M @ g.Q


def prior_pen(g, Zs):
    L = {s: knn_laplacian(Zs[s]) for s in SITES}
    n = {s: len(g.levels[s]) for s in SITES}
    return P_from_blocks(g, L, lambda La, Lb: np.kron(La, np.eye(len(Lb))) + np.kron(np.eye(len(La)), Lb))


BIG = 1e5   # penalty on directions outside the span of the vectors (the linear basis forbids them)


def kernel_basis_pen(g, Zs):
    def split(C):
        w, V = np.linalg.eigh(C); keep = w > 1e-10 * w.max()
        Vk = V[:, keep]
        return (Vk / w[keep]) @ Vk.T, Vk @ Vk.T
    parts = {s: split(Zs[s] @ Zs[s].T) for s in SITES}
    Pm = g.Q.shape[0]; M = np.zeros((Pm, Pm))
    for s in SITES:
        Ci, Pr = parts[s]; n = len(Pr)
        M[g.slices[s], g.slices[s]] = Ci + BIG * (np.eye(n) - Pr)
    for p in ("AB", "AX", "BX"):
        (Ca, Pa), (Cb, Pb) = parts[p[0]], parts[p[1]]
        M[g.slices[p], g.slices[p]] = np.kron(Ca, Cb) + BIG * (np.eye(len(Pa) * len(Pb)) - np.kron(Pa, Pb))
    return g.Q.T @ M @ g.Q


def design_basis(g, Zs, tr, y):
    idx = g.site_idx
    blocks = [np.ones((g.n, 1))] + [Zs[s][idx[s]] for s in SITES]
    for a, b in (("A", "B"), ("A", "X"), ("B", "X")):
        blocks.append(np.einsum("ni,nj->nij", Zs[a][idx[a]], Zs[b][idx[b]]).reshape(g.n, -1))
    Zd = np.hstack(blocks)
    A = Zd[tr].T @ Zd[tr]; A[np.diag_indices_from(A)] += 1.0; A[0, 0] -= 1.0
    return Zd @ np.linalg.solve(A, Zd[tr].T @ y[tr])


def vector_sets(g):
    out = {}
    for name in SETS:
        out[name] = {s: standardise(raw_matrix(name, s, g.levels[s])) for s in SITES}
    return out


def part_r1():
    os.chdir(os.environ["DL_REPO"])
    d = pd.read_parquet("data/interim/castelli_raw.parquet").reset_index(drop=True)
    t0 = time.time(); g = E.Grid(d, PROPS); print(f"grid n={g.n} p={g.p} {time.time() - t0:.0f}s", flush=True)
    V = vector_sets(g)
    pens = {"free": 1e-3 * g.pen["ridge"]}
    for name in SETS:
        pens[f"prior_{name}"] = 1e-3 * g.pen["ridge"] + 0.1 * prior_pen(g, V[name])
        if name in FULLRANK:
            pens[f"basis_{name}"] = kernel_basis_pen(g, V[name])
    print(f"penalties {len(pens)} built {time.time() - t0:.0f}s", flush=True)
    GtG = g.G.T @ g.G
    Gty = {p: g.G.T @ g.y[p] for p in PROPS}
    rows = []
    rng = np.random.default_rng(2026)
    for k in (11, 19, 30):
        for rep in range(3):
            sa = rng.choice(52, k, replace=False); sb = rng.choice(52, k, replace=False)
            hid = np.isin(g.site_idx["A"], sa) & np.isin(g.site_idx["B"], sb)
            tr = np.flatnonzero(~hid); H = g.G[hid]
            A0 = GtG - H.T @ H
            rhs = {p: Gty[p] - H.T @ g.y[p][hid] for p in PROPS}
            rec = {p: {"block": f"{k}#{rep}", "property": p, "hidden": int(hid.sum())} for p in PROPS}
            for name, pen in pens.items():
                Am = A0 + pen; Am[np.diag_indices_from(Am)] += 1e-8
                cf = sla.cho_factor(Am, lower=True, check_finite=False)
                for p in PROPS:
                    th = sla.cho_solve(cf, rhs[p], check_finite=False)
                    rec[p][name] = g.response_mae(g.G @ th, p, hid)[0] if False else _mae_touch(g, g.G @ th, p, hid)
            for name in SETS:
                Zs = V[name]
                Zp = {s: pca(Zs[s], min(10, len(g.levels[s]) - 1, Zs[s].shape[1])) for s in SITES}
                for p in PROPS:
                    if name not in FULLRANK:
                        rec[p][f"basis_{name}"] = _mae_touch(g, design_basis(g, Zs, tr, g.y[p]), p, hid)
                    rec[p][f"pca10_{name}"] = _mae_touch(g, design_basis(g, Zp, tr, g.y[p]), p, hid)
            rows += list(rec.values())
            print(f"block {k}#{rep} done {time.time() - t0:.0f}s", flush=True)
            pd.DataFrame(rows).to_csv(f"{OUT}/emb_r1.csv", index=False)


def _mae_touch(g, f, prop, hid):
    s, t, delta = g.edges[prop]
    keep = hid[s] | hid[t]
    return float(np.mean(np.abs(delta[keep] - (f[t] - f[s])[keep])))


def part_r2():
    os.chdir(os.environ["DL_REPO"])
    import run_regularization_baselines as mh
    from prfield.splits import observation as obs
    frame = pd.read_parquet("data/interim/castelli_raw.parquet").copy()
    rows = []; t0 = time.time()
    for panel, a, b in mh.panel_definitions(frame):
        sub = frame[frame.site_A.isin(a) & frame.site_B.isin(b)].reset_index(drop=True)
        g = E.Grid(sub, PROPS); V = vector_sets(g)
        for name in SETS:
            g.pen[f"prior_{name}"] = prior_pen(g, V[name])
        for cov in (0.05, 0.10, 0.20, 0.30, 0.50):
            for seed in (0, 1, 2):
                split = obs.random_nodes(sub, cov, seed=seed)
                ids = set(split.train_nodes(sub).sample_id)
                tr = np.array([g.id[x] for x in sub.sample_id if x in ids]); mask = np.ones(g.n, bool); mask[tr] = False
                for p in PROPS:
                    rec = {"panel": panel, "coverage": cov, "seed": seed, "property": p}
                    th, _ = g.tuned_fit(tr, p, "ridge", seed); rec["ridge"] = g.response_mae(th, p, mask)[0]
                    for name in SETS:
                        th, _ = g.tuned_fit(tr, p, f"prior_{name}", seed)
                        rec[f"prior_{name}"] = g.response_mae(th, p, mask)[0]
                    rows.append(rec)
        print(f"{panel} done {time.time() - t0:.0f}s", flush=True)
        pd.DataFrame(rows).to_csv(f"{OUT}/emb_r2.csv", index=False)


def part_r3():
    """Leave-one-element-out maps with closed-form inner leave-one-out selection (kernel ridge)."""
    os.chdir(os.environ["DL_REPO"])
    d = pd.read_parquet("data/interim/castelli_raw.parquet").reset_index(drop=True)
    lam_grid = np.logspace(-4, 3, 15); gam_grid = np.logspace(-2, 1, 7)
    rows = []
    for site in ("A", "B"):
        labels = sorted(d[f"site_{site}"].unique())
        for p in PROPS:
            eff = d.groupby(f"site_{site}")[p].mean().reindex(labels).to_numpy() - d[p].mean()
            for name in SETS:
                M = raw_matrix(name, site, labels)
                for kind in ("linear", "rbf"):
                    errs = []
                    for i in range(len(labels)):
                        tr = np.array([j for j in range(len(labels)) if j != i])
                        Z = standardise(M, tr); dz = Z.shape[1]
                        mu = eff[tr].mean(); yt = eff[tr] - mu
                        gams = [None] if kind == "linear" else list(gam_grid)
                        best = (np.inf, None)
                        for gm in gams:
                            K = _kern(Z[tr], Z[tr], gm, dz, kind)
                            for lam in lam_grid:
                                Hi = np.linalg.inv(K + lam * np.eye(len(tr)))
                                e = np.sum(np.abs((Hi @ yt) / np.diag(Hi)))
                                if e < best[0]:
                                    best = (e, (lam, gm, Hi))
                        lam, gm, Hi = best[1]
                        k = _kern(Z[[i]], Z[tr], gm, dz, kind)[0]
                        errs.append(abs(float(k @ (Hi @ yt) + mu) - eff[i]))
                    rows.append({"site": site, "property": p, "set": name, "map": kind, "mae": float(np.mean(errs))})
                print(site, p, name, "done", flush=True)
                pd.DataFrame(rows).to_csv(f"{OUT}/emb_r3.csv", index=False)


def _kern(Za, Zb, gm, dz, kind):
    if kind == "linear":
        return Za @ Zb.T + 1.0
    return np.exp(-gm * ((Za[:, None] - Zb[None]) ** 2).sum(-1) / dz)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--part", required=True); a = ap.parse_args()
    {"r1": part_r1, "r2": part_r2, "r3": part_r3}[a.part]()
