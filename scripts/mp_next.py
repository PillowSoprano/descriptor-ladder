"""Rank the ABX3 perovskite compositions the Materials Project has not computed.

Grid: every combination of the A-site elements, B-site elements and anions that occur in the
Materials Project's perovskite entries (database version 2026.09.28). Computed set: the distinct
(A, B, X) of those entries. Rule: the descriptor-aware rule of the main text (prior precision
0.1 * descriptor Laplacian + 1e-3 * I in the identified parameter space, target = every substitution
response of the grid, noise variance 1), started from the computed set. No property value is used.

Also reported, label-free: the share of the summed posterior variance of all substitution responses
that the ranked compositions remove, against random and charge-balanced random choices of the same size.

--validate runs the memory-saving implementation and a direct dense one on a small subgrid.
"""
from __future__ import annotations

import argparse
import itertools
import os
import sys
import time

W = os.path.dirname(os.path.abspath(__file__))
R = os.environ.get("DL_REPO", os.path.dirname(W))
sys.path.insert(0, R + "/src")
sys.path.insert(0, R + "/scripts")
os.chdir(R)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy.linalg as sla  # noqa: E402
import scipy.sparse as sp  # noqa: E402

import run_regularization_baselines as mh  # noqa: E402
from prfield.descriptors import elemental as el  # noqa: E402
from prfield.models import hybrid  # noqa: E402
from prfield.schema import SITES  # noqa: E402

ANION_Q = {"O": 2, "S": 2, "Se": 2, "F": 1, "Cl": 1, "Br": 1, "I": 1, "H": 1, "N": 3}
LAM_DESIGN, EPS = 0.1, 1e-3


def mp_computed():
    c = pd.read_csv("reports/mp_perovskite_compositions.csv").drop_duplicates(["A", "B", "X"])
    return c[["A", "B", "X"]].reset_index(drop=True)


def charge_balanced(a, b, x):
    from pymatgen.core.periodic_table import Element
    need = 3 * ANION_Q[x]
    oa = [o for o in Element(a).common_oxidation_states if o > 0]
    ob = [o for o in Element(b).common_oxidation_states if o > 0]
    return any(i + j == need for i in oa for j in ob)


def build(levels, computed_keys, dtype=np.float32, chunk=4000, target_keys=None):
    """Rows (uncomputed first), G in the identified space, M = T^T T, prior precision.

    target_keys: compositions whose substitution responses form the target and from which the
    uncomputed candidates are drawn (default: every combination). Computed compositions outside
    it stay in the design as information."""
    rows = list(itertools.product(levels["A"], levels["B"], levels["X"]))
    frame = pd.DataFrame(rows, columns=["site_A", "site_B", "site_X"])
    frame["computed"] = [(a, b, x[:-1]) in computed_keys for a, b, x in rows]
    frame["target"] = True if target_keys is None else [(a, b, x[:-1]) in target_keys for a, b, x in rows]
    frame = frame[frame.target | frame.computed]
    frame = frame.sort_values("computed", kind="stable").reset_index(drop=True)
    desc = {s: el.physical_descriptors(levels[s], "element" if s in ("A", "B") else "auto") for s in SITES}
    X, slices = hybrid._design_and_slices(frame, levels)
    X = sp.csr_matrix(X)
    P = X.shape[1]
    Q = sla.null_space(hybrid._constraints(levels, slices, P).toarray())
    L = Q.T @ (mh.metric_matrix(desc, levels, slices, P) @ Q)
    p = Q.shape[1]
    prec = LAM_DESIGN * L + EPS * np.eye(p)
    del L
    n = len(frame)
    G = np.empty((n, p), dtype=dtype)
    GtG = None
    for i in range(0, n, chunk):
        Gc = np.asarray(X[i:i + chunk] @ Q)
        G[i:i + chunk] = Gc
    del Q
    M = np.zeros((p, p))
    tgt = frame.target.to_numpy()
    for s in SITES:
        others = [o for o in SITES if o != s]
        key = frame[[f"site_{o}" for o in others]].astype(str).agg("|".join, axis=1).where(tgt, None)
        codes, uniq = pd.factorize(key)          # -1 for rows outside the target
        size = np.bincount(codes[codes >= 0], minlength=len(uniq))
        wrow = np.where(codes >= 0, size[np.clip(codes, 0, None)], 0).astype(np.float64)
        keep = codes >= 0
        Ind = sp.csr_matrix((np.ones(int(keep.sum())), (codes[keep], np.flatnonzero(keep))), shape=(len(uniq), n))
        S = np.zeros((len(uniq), p))
        for i in range(0, n, chunk):
            Gc = G[i:i + chunk].astype(np.float64)
            S += Ind[:, i:i + chunk] @ Gc
            M += (Gc * wrow[i:i + chunk, None]).T @ Gc
        M -= S.T @ S
        del S
    del GtG
    return frame, G, M, prec


def greedy(G, M, prec, n_comp, n_pick, chunk=4000, log=True):
    """Descriptor-aware rule from the computed rows (the last n_comp rows of G)."""
    n, p = G.shape
    nc = n - n_comp
    if isinstance(prec, dict):          # {"Sigma": posterior covariance already formed}
        Sigma = prec.pop("Sigma")
    else:
        Gs = G[nc:].astype(np.float64)
        Sigma = np.linalg.inv(prec + Gs.T @ Gs)
        del Gs
    V0 = float(np.sum(M * Sigma))
    At = np.empty((nc, p), dtype=G.dtype)
    Bt = np.empty((nc, p), dtype=G.dtype)
    for i in range(0, nc, chunk):
        a = G[i:min(i + chunk, nc)].astype(np.float64) @ Sigma
        At[i:i + chunk] = a
        Bt[i:i + chunk] = a @ M
    single = np.einsum("ij,ij->i", At, Bt) / (1.0 + np.einsum("ij,ij->i", G[:nc], At))
    avail = np.ones(nc, bool)
    order, gains = [], []
    t0 = time.time()
    for step in range(n_pick):
        num = np.einsum("ij,ij->i", At, Bt)
        den = 1.0 + np.einsum("ij,ij->i", G[:nc], At)
        score = np.where(avail, num / den, -np.inf)
        j = int(np.argmax(score))
        order.append(j); gains.append(float(score[j])); avail[j] = False
        w = At[j].astype(np.float64)
        Mw = w @ M
        gw = (G[:nc] @ w.astype(G.dtype)).astype(np.float64) / den[j]
        for i in range(0, nc, chunk):
            At[i:i + chunk] -= np.outer(gw[i:i + chunk], w).astype(G.dtype)
            Bt[i:i + chunk] -= np.outer(gw[i:i + chunk], Mw).astype(G.dtype)
        if log and (step + 1) % 20 == 0:
            print(f"pick {step + 1}: {time.time() - t0:.0f}s", flush=True)
    return np.array(order), np.array(gains), V0, Sigma, single


def set_reduction(G, M, Sigma, idx):
    """Exact reduction of tr(M Sigma) from adding the rows idx together (Woodbury)."""
    Gi = G[idx].astype(np.float64)
    A = Sigma @ Gi.T
    K = np.eye(len(idx)) + Gi @ A
    return float(np.trace(np.linalg.solve(K, A.T @ (M @ A))))


def validate():
    """Small subgrid: memory-saving pipeline against a direct dense computation with explicit T."""
    comp = mp_computed()
    keys = set(map(tuple, comp.values))
    A = comp.A.value_counts().index[:9].tolist(); B = comp.B.value_counts().index[:8].tolist()
    levels = {"A": sorted(A), "B": sorted(B), "X": ["Cl3", "F3", "O3"]}
    rng = np.random.default_rng(1)
    allk = [(a, b, x[:-1]) for a, b, x in itertools.product(levels["A"], levels["B"], levels["X"])]
    tk = {k for k in allk if rng.random() < 0.7}
    frame, G, M, prec = build(levels, keys, dtype=np.float64, target_keys=tk)
    nc = int((~frame.computed).sum()); n_comp = len(frame) - nc
    # explicit target rows
    rows = []
    ft = frame[frame.target]
    for s in SITES:
        others = [o for o in SITES if o != s]
        for _, idx in ft.groupby([f"site_{o}" for o in others]).indices.items():
            idx = ft.index.to_numpy()[idx]
            for i, j in itertools.combinations(idx, 2):
                rows.append(G[j] - G[i])
    T = np.array(rows)
    print("M formula vs explicit T^T T, max abs diff:", float(np.abs(M - T.T @ T).max()))
    order64, gains64, V0, Sigma, _ = greedy(G, M, prec, n_comp, 15, log=False)
    _, G32, M32, prec32 = build(levels, keys, dtype=np.float32, target_keys=tk)
    order32, gains32, _, _, _ = greedy(G32, M32, prec32, n_comp, 15, log=False)
    # direct: Sigma updated explicitly, score by trace reduction of each candidate
    S = Sigma.copy(); direct = []; avail = np.ones(nc, bool)
    for _ in range(15):
        best, bj = -np.inf, -1
        for j in np.flatnonzero(avail):
            g = G[j]; Sg = S @ g
            red = float(Sg @ M @ Sg) / (1.0 + g @ Sg)
            if red > best:
                best, bj = red, j
        direct.append(bj); avail[bj] = False
        g = G[bj]; Sg = S @ g; S = S - np.outer(Sg, Sg) / (1.0 + g @ Sg)
    print("picks float64 == direct:", list(order64) == direct, "; float32 == direct:", list(order32) == direct)
    print("sum of greedy gains vs exact set reduction:", round(sum(gains64), 6), round(set_reduction(G, M, Sigma, order64), 6))
    print("subgrid", frame.shape, "computed", n_comp, "V0", round(V0, 3))


# Elements the database's site assignment places on A or B that are not cations of an ABX3 perovskite
# (fragments of molecular cations such as ammonium, and anion-forming non-metals), and elements
# without a stable or long-lived isotope. They are left out of the grid for the ranked list.
NON_CATION = {"H", "C", "N", "O", "F", "S", "Cl", "Se", "Br", "I"}
RADIOACTIVE = {"Tc", "Pm", "Ac", "Pa", "Np", "Pu"}


class _Tee:
    """Copy standard output to mp_next_log.txt, which the Supporting Information table reads."""

    def __init__(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.file, self.stdout = open(path, "w"), sys.stdout

    def write(self, text):
        self.stdout.write(text); self.file.write(text)

    def flush(self):
        self.stdout.flush(); self.file.flush()


def main(n_pick):
    sys.stdout = _Tee(os.path.dirname(W) + "/reports/experiments/mp_next_log.txt")
    t0 = time.time()
    comp = mp_computed()
    drop = comp.A.isin(NON_CATION | RADIOACTIVE) | comp.B.isin(NON_CATION | RADIOACTIVE)
    print(f"computed compositions with an excluded A or B occupant: {int(drop.sum())} of {len(comp)}", flush=True)
    comp = comp[~drop].reset_index(drop=True)
    keys = set(map(tuple, comp.values))
    levels = {"A": sorted(comp.A.unique()), "B": sorted(comp.B.unique()), "X": sorted(x + "3" for x in comp.X.unique())}
    # geometric window: tolerance and octahedral factors within the central 90% of the database's own perovskites
    from pymatgen.core.periodic_table import Element
    rc = {e: float(Element(e).average_cationic_radius) for e in set(levels["A"]) | set(levels["B"])}
    ra = {x[:-1]: float(Element(x[:-1]).average_anionic_radius) for x in levels["X"]}
    ra["H"] = 1.40                                   # hydride; no anionic radius in the table
    geom = lambda a, b, x: ((rc[a] + ra[x]) / (np.sqrt(2) * (rc[b] + ra[x])), rc[b] / ra[x])  # noqa: E731
    tm = np.array([geom(a, b, x) for a, b, x in keys])
    tlo, thi = np.quantile(tm[:, 0], [0.05, 0.95]); mlo, mhi = np.quantile(tm[:, 1], [0.05, 0.95])
    target = {(a, b, x[:-1]) for a, b, x in itertools.product(levels["A"], levels["B"], levels["X"])
              if a != b and tlo <= geom(a, b, x[:-1])[0] <= thi and mlo <= geom(a, b, x[:-1])[1] <= mhi}
    print(f"window t {tlo:.3f}-{thi:.3f}, mu {mlo:.3f}-{mhi:.3f}; target compositions {len(target)}, "
          f"computed inside {len(target & keys)}", flush=True)
    frame, G, M, prec = build(levels, keys, target_keys=target)
    nc = int((~frame.computed).sum()); n_comp = len(frame) - nc
    print(f"rows {len(frame)}, computed {n_comp}, uncomputed candidates {nc}, p {G.shape[1]}; set-up {time.time() - t0:.0f}s", flush=True)
    Gs = G[nc:].astype(np.float64)
    holder = {"Sigma": np.linalg.inv(prec + Gs.T @ Gs)}
    del Gs, prec
    order, gains, V0, Sigma, single = greedy(G, M, holder, n_comp, n_pick)
    pool = frame.iloc[:nc].reset_index(drop=True)
    cb = np.array([charge_balanced(a, b, x[:-1]) for a, b, x in zip(pool.site_A, pool.site_B, pool.site_X)])
    rng = np.random.default_rng(0)
    rows = []
    for k in (50, 100, 200):
        rule = set_reduction(G, M, Sigma, order[:k])
        rnd = [set_reduction(G, M, Sigma, rng.choice(nc, k, replace=False)) for _ in range(10)]
        cbr = [set_reduction(G, M, Sigma, rng.choice(np.flatnonzero(cb), k, replace=False)) for _ in range(10)]
        rows.append({"k": k, "V0": V0, "rule": rule, "random_mean": np.mean(rnd), "random_max": np.max(rnd),
                     "cb_random_mean": np.mean(cbr), "cb_random_max": np.max(cbr)})
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(os.path.dirname(W) + "/reports/experiments/mp_next_variance.csv", index=False)
    # the ranked list, with what each composition adds to the computed set
    pair_any = comp.groupby(["A", "B"]).size()
    a_x = set(zip(comp.A, comp.X)); b_x = set(zip(comp.B, comp.X))
    out = pool.iloc[order].copy().reset_index(drop=True)
    out.insert(0, "rank", np.arange(1, len(out) + 1))
    out["X"] = out.site_X.str[:-1]
    out["formula"] = out.site_A + out.site_B + out.X + "3"
    out["variance_removed_share"] = gains / V0
    out["cumulative_share"] = np.cumsum(gains) / V0
    out["AB_pair_in_MP"] = [int(pair_any.get((a, b), 0)) for a, b in zip(out.site_A, out.site_B)]
    out["A_with_X_in_MP"] = [(a, x) in a_x for a, x in zip(out.site_A, out.X)]
    out["B_with_X_in_MP"] = [(b, x) in b_x for b, x in zip(out.site_B, out.X)]
    out["charge_balanced"] = cb[order]
    gt = np.array([geom(a, b, x) for a, b, x in zip(out.site_A, out.site_B, out.X)])
    out["tolerance_factor"], out["octahedral_factor"] = gt[:, 0].round(3), gt[:, 1].round(3)
    out[["rank", "formula", "site_A", "site_B", "X", "AB_pair_in_MP", "A_with_X_in_MP", "B_with_X_in_MP",
         "charge_balanced", "tolerance_factor", "octahedral_factor", "variance_removed_share", "cumulative_share"]].to_csv(os.path.dirname(W) + "/reports/experiments/mp_next_ranked.csv", index=False)
    print(f"done {time.time() - t0:.0f}s; charge-balanced share of pool {cb.mean():.3f}, of picks {cb[order].mean():.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--validate", action="store_true"); ap.add_argument("--n", type=int, default=200)
    a = ap.parse_args()
    validate() if a.validate else main(a.n)
