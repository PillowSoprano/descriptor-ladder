"""The descriptor ladder on the Faber et al. elpasolite grid (ABC2D6, sites x1..x4, groups III-VI).

Same additive pair model as the perovskite analyses, written for four sites: an intercept, one effect
per element and site, and one interaction per pair of elements on two sites (six pair blocks), with
sum-to-zero constraints, worked in the identified parameter space. The similarity prior uses the
paper's three-nearest-neighbour descriptor Laplacian per site and the Cartesian-product Laplacian on
pair blocks; free element effects use a ridge penalty. Substitution responses are pairs of
compositions that differ at exactly one site.

Usage: DL_REPO=... python3 -I grid4.py --part read|rung1|rung2|design --seeds 0 1 2
"""
from __future__ import annotations

import argparse
import itertools
import os
os.environ.setdefault("DL_REPO", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import sys
import time

sys.path.insert(0, os.environ["DL_REPO"] + "/src")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy.linalg as sla  # noqa: E402

from prfield.descriptors import elemental as el  # noqa: E402
from prfield.models.hybrid import level_laplacian  # noqa: E402

W = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("DL_OUT", os.path.dirname(W) + "/reports/experiments")
DATA = os.path.dirname(W) + "/data/raw/elpasolite/elpasolite_III_VI.csv"
S4 = ("x1", "x2", "x3", "x4")
PAIRS4 = list(itertools.combinations(range(4), 2))
LAMS = tuple(float(v) for v in np.logspace(-6, 2, 9))
PROP = "formation_energy_per_atom"


class Grid4:
    def __init__(self, frame, shuffled=True):
        self.sub = frame.reset_index(drop=True)
        self.n = len(self.sub)
        self.levels = [sorted(self.sub[s].unique().tolist()) for s in S4]
        self.idx = [self.sub[s].map({l: i for i, l in enumerate(self.levels[k])}).to_numpy() for k, s in enumerate(S4)]
        m = [len(l) for l in self.levels]
        # one-hot design
        cols, self.sl, off = [np.zeros(self.n, int)], {}, 1
        for k in range(4):
            cols.append(off + self.idx[k]); self.sl[k] = slice(off, off + m[k]); off += m[k]
        for (a, b) in PAIRS4:
            cols.append(off + self.idx[a] * m[b] + self.idx[b]); self.sl[(a, b)] = slice(off, off + m[a] * m[b]); off += m[a] * m[b]
        P = off
        X = np.zeros((self.n, P))
        for c in cols:
            X[np.arange(self.n), c] = 1.0
        # constraints
        C = []
        for k in range(4):
            r = np.zeros(P); r[self.sl[k]] = 1; C.append(r)
        for (a, b) in PAIRS4:
            base = self.sl[(a, b)].start
            for i in range(m[a]):
                r = np.zeros(P); r[base + i * m[b]: base + (i + 1) * m[b]] = 1; C.append(r)
            for j in range(m[b]):
                r = np.zeros(P); r[base + j: base + m[a] * m[b]: m[b]] = 1; C.append(r)
        Q = sla.null_space(np.array(C))
        self.G = X @ Q
        self.p = self.G.shape[1]
        self.y = self.sub[PROP].to_numpy(float)
        # descriptors and penalties
        self.desc = [el.physical_descriptors(self.levels[k], "element") for k in range(4)]
        L = [level_laplacian(self.desc[k], self.levels[k], k=3) for k in range(4)]
        Lfull = np.zeros((P, P)); D = np.zeros(P)
        for k in range(4):
            Lfull[self.sl[k], self.sl[k]] = L[k]; D[self.sl[k]] = 1
        for (a, b) in PAIRS4:
            Lfull[self.sl[(a, b)], self.sl[(a, b)]] = np.kron(L[a], np.eye(m[b])) + np.kron(np.eye(m[a]), L[b])
            D[self.sl[(a, b)]] = 1
        self.pen = {"ridge": Q.T @ (D[:, None] * Q), "laplacian": Q.T @ Lfull @ Q}
        if shuffled:
            rng = np.random.default_rng(7919)
            Ls = []
            for k in range(4):
                fr = self.desc[k].frame.copy()
                fr.loc[:, :] = fr.to_numpy(float)[rng.permutation(len(fr))]
                Ls.append(level_laplacian(el.ElementalDescriptors(site=S4[k], frame=fr, kind="shuffled"), self.levels[k], k=3))
            Lsh = np.zeros((P, P))
            for k in range(4):
                Lsh[self.sl[k], self.sl[k]] = Ls[k]
            for (a, b) in PAIRS4:
                Lsh[self.sl[(a, b)], self.sl[(a, b)]] = np.kron(Ls[a], np.eye(m[b])) + np.kron(np.eye(m[a]), Ls[b])
            self.pen["shuffled"] = Q.T @ Lsh @ Q
        # substitution responses: compositions that differ at exactly one site
        src, dst = [], []
        key = np.stack(self.idx, 1)
        for k in range(4):
            others = [j for j in range(4) if j != k]
            code = key[:, others[0]] * 144 + key[:, others[1]] * 12 + key[:, others[2]]
            groups = {}
            for i, c in enumerate(code):
                groups.setdefault(int(c), []).append(i)
            for members in groups.values():
                for u, v in itertools.combinations(members, 2):
                    src.append(u); dst.append(v)
        self.src, self.dst = np.array(src), np.array(dst)
        self.delta = self.y[self.dst] - self.y[self.src]
        self.m = m

    # ----- fitting -----
    def _solve(self, gram, rhs, pen, lam):
        A = gram + lam * pen
        A[np.diag_indices_from(A)] += 1e-8
        try:
            return sla.cho_solve(sla.cho_factor(A, lower=True, check_finite=False), rhs, check_finite=False)
        except np.linalg.LinAlgError:
            return np.linalg.lstsq(A, rhs, rcond=None)[0]

    def fit(self, tr, kind, lam):
        Gt = self.G[tr]
        return self._solve(Gt.T @ Gt, Gt.T @ self.y[tr], self.pen["ridge" if kind == "minnorm" else kind],
                           0.0 if kind == "minnorm" else lam)

    def mae(self, f, mask, both=True):
        keep = (mask[self.src] & mask[self.dst]) if both else (mask[self.src] | mask[self.dst])
        return float(np.mean(np.abs(self.delta[keep] - (f[self.dst] - f[self.src])[keep]))), int(keep.sum())

    def tuned(self, tr, kind, seed):
        rng = np.random.default_rng(100_000 + 100 * seed)
        loss = np.zeros(len(LAMS)); nf = 0
        for _ in range(3):
            perm = rng.permutation(len(tr)); k = int(round(2 / 3 * len(tr)))
            itr, ival = tr[perm[:k]], tr[perm[k:]]
            m = np.zeros(self.n, bool); m[ival] = True
            if not (m[self.src] & m[self.dst]).any():
                continue
            Gt = self.G[itr]; gram, rhs = Gt.T @ Gt, Gt.T @ self.y[itr]
            for i, lam in enumerate(LAMS):
                loss[i] += self.mae(self.G @ self._solve(gram, rhs, self.pen[kind], lam), m)[0]
            nf += 1
        lam = LAMS[int(np.argmin(loss))] if nf else LAMS[0]
        return self.G @ self.fit(tr, kind, lam), lam

    def basis(self, tr):
        """Linear descriptor basis: intercept, descriptors per site and pairwise products, ridge penalty 1."""
        phis = []
        for k in range(4):
            M = np.asarray(self.desc[k].matrix(self.levels[k], allow_missing=True), float)
            seen = np.unique(self.idx[k][tr])
            mu = np.nanmean(M[seen], 0); M = np.where(np.isnan(M), mu, M)
            sd = M[seen].std(0); Z = (M - M[seen].mean(0)) / np.where(sd > 0, sd, 1)
            phis.append(Z[self.idx[k]])
        blocks = [np.ones((self.n, 1))] + phis + [np.einsum("ni,nj->nij", phis[a], phis[b]).reshape(self.n, -1) for a, b in PAIRS4]
        Zd = np.hstack(blocks)
        A = Zd[tr].T @ Zd[tr] + np.eye(Zd.shape[1]); A[0, 0] -= 1
        return Zd @ np.linalg.solve(A, Zd[tr].T @ self.y[tr])

    # ----- design -----
    def target_matrix(self):
        R = self.G[self.dst] - self.G[self.src]
        return R.T @ R

    def vopt_order(self, pool, kind, M, n_pick, rng, w=0.1, eps=1e-3):
        Sigma = np.linalg.inv(w * self.pen[kind] + eps * np.eye(self.p))
        Gc = self.G[pool]; A = Sigma @ Gc.T; B = M @ A
        avail = np.ones(len(pool), bool); order = []
        for _ in range(min(n_pick, len(pool))):
            num = np.einsum("ij,ij->j", A, B); den = 1.0 + np.einsum("ij,ji->i", Gc, A)
            sc = num / den; scale = np.abs(sc[avail]).max()
            sc = np.where(avail, sc + 1e-12 * scale * rng.random(len(sc)), -np.inf)
            j = int(np.argmax(sc)); order.append(pool[j]); avail[j] = False
            wv = A[:, j].copy(); c = den[j]; gw = Gc @ wv
            A -= np.outer(wv, gw) / c; B -= np.outer(M @ wv, gw) / c
        return np.array(order)


def charge_balanced(g):
    from pymatgen.core.periodic_table import Element
    ox = {e: sorted(set(Element(e).common_oxidation_states)) for e in set().union(*g.levels)}
    out = np.zeros(g.n, bool)
    for i, (a, b, c, d) in enumerate(zip(*(g.sub[s] for s in S4))):
        out[i] = any(qa + qb + 2 * qc + 6 * qd == 0 for qa in ox[a] for qb in ox[b] for qc in ox[c] for qd in ox[d] if qd < 0)
    return out


def direction_states(G):
    g = np.linalg.eigvalsh(G.T @ G)
    p = len(g)
    return {"undetermined": float(np.mean(g < 1e-9)), "barely": float(np.mean((g >= 1e-9) & (g < 1))),
            "many": float(np.mean(g >= 1))}


def part_read(g):
    rank = np.linalg.matrix_rank(g.G)
    rows = [{"coverage": 1.0, "n": g.n, "p_space": g.p, "rank": int(rank), "n_over_p": g.n / g.p, **direction_states(g.G)}]
    rng = np.random.default_rng(0)
    for cov in (0.025, 0.05, 0.075, 0.10, 0.15, 0.20, 0.30, 0.50):
        tr = rng.choice(g.n, int(round(cov * g.n)), replace=False)
        rows.append({"coverage": cov, "n": len(tr), "p_space": g.p, "rank": int(np.linalg.matrix_rank(g.G[tr])),
                     "n_over_p": len(tr) / g.p, **direction_states(g.G[tr])})
    r = pd.DataFrame(rows); r.to_csv(f"{OUT}/elp_reading.csv", index=False); print(r.round(3).to_string())
    cb = charge_balanced(g); print("charge-balanced compositions:", int(cb.sum()), "of", g.n)
    print("responses:", len(g.src), "levels:", g.m)
    missing = {S4[k]: g.desc[k].frame.columns[g.desc[k].frame.isna().any()].tolist() for k in range(4)}
    print("descriptor columns with missing values:", missing)


def part_rung1(g):
    rows = []
    for (a, b) in ((0, 1), (2, 3)):
        for k in (3, 5, 7):
            for rep in range(3):
                rng = np.random.default_rng(1000 * a + 10 * k + rep)
                sa = rng.choice(12, k, replace=False); sb = rng.choice(12, k, replace=False)
                hid = np.isin(g.idx[a], sa) & np.isin(g.idx[b], sb)
                tr = np.flatnonzero(~hid)
                rec = {"design": f"block {S4[a]}x{S4[b]} k={k} #{rep}", "n_train": len(tr), "hidden": int(hid.sum())}
                rec["free"], rec["n_test"] = g.mae(g.G @ g.fit(tr, "ridge", 1e-3), hid, both=False)
                rec["prior"] = g.mae(g.G @ g.fit(tr, "laplacian", 0.1) if False else g.G @ g._solve(
                    g.G[tr].T @ g.G[tr], g.G[tr].T @ g.y[tr], 1e-3 * g.pen["ridge"] + 0.1 * g.pen["laplacian"], 1.0), hid, both=False)[0]
                rec["basis"] = g.mae(g.basis(tr), hid, both=False)[0]
                f, _ = g.tuned(tr, "ridge", rep); rec["tuned_ridge"] = g.mae(f, hid, both=False)[0]
                rows.append(rec); print(rec, flush=True)
    pd.DataFrame(rows).to_csv(f"{OUT}/elp_rung1.csv", index=False)


def part_rung2(g, seeds):
    rows = []
    for cov in (0.025, 0.05, 0.075, 0.10, 0.15, 0.20, 0.30, 0.50, 0.70, 0.90):
        for seed in seeds:
            rng = np.random.default_rng(seed)
            tr = rng.choice(g.n, int(round(cov * g.n)), replace=False)
            hid = np.ones(g.n, bool); hid[tr] = False
            rec = {"coverage": cov, "seed": seed, "n_train": len(tr), "n_over_p": len(tr) / g.p}
            for kind in ("ridge", "laplacian", "shuffled"):
                f, lam = g.tuned(tr, kind, seed); rec[kind], rec["n_test"] = g.mae(f, hid); rec[f"lam_{kind}"] = lam
            rec["minnorm"] = g.mae(g.G @ g.fit(tr, "minnorm", 0), hid)[0]
            rows.append(rec); print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()}, flush=True)
    pd.DataFrame(rows).to_csv(f"{OUT}/elp_rung2.csv", index=False)


def part_design(g, seeds):
    budgets = (0.025, 0.05, 0.075, 0.10, 0.15, 0.20, 0.30)
    M = g.target_matrix(); cb = charge_balanced(g)
    rows = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        test = rng.choice(g.n, int(round(0.25 * g.n)), replace=False)
        mask = np.zeros(g.n, bool); mask[test] = True; pool = np.flatnonzero(~mask)
        nmax = int(round(max(budgets) * g.n))
        srng = np.random.default_rng(100 + seed)
        core = {k: set(srng.choice(12, 6, replace=False)) for k in (2, 3)}
        wcore = np.where(np.isin(g.idx[2][pool], list(core[2])) & np.isin(g.idx[3][pool], list(core[3])), 9.0, 1.0)
        orders = {"random": srng.permutation(pool),
                  "charge_balanced_first": np.concatenate([srng.permutation(pool[cb[pool]]), srng.permutation(pool[~cb[pool]])]),
                  "core": pool[srng.choice(len(pool), len(pool), replace=False, p=wcore / wcore.sum())]}
        for kind, name in (("ridge", "design_only"), ("laplacian", "descriptor_aware")):
            t0 = time.time(); orders[name] = g.vopt_order(pool, kind, M, nmax, srng); print(name, "order", round(time.time() - t0), "s", flush=True)
        for name, order in orders.items():
            for bud in budgets:
                tr = np.asarray(order[:int(round(bud * g.n))])
                rec = {"seed": seed, "strategy": name, "coverage": bud, "n_computed": len(tr)}
                rec["prior_w01"] = g.mae(g.G @ g._solve(g.G[tr].T @ g.G[tr], g.G[tr].T @ g.y[tr], 1e-3 * g.pen["ridge"] + 0.1 * g.pen["laplacian"], 1.0), mask)[0]
                f, _ = g.tuned(tr, "ridge", seed); rec["tuned_ridge"] = g.mae(f, mask)[0]
                f, _ = g.tuned(tr, "laplacian", seed); rec["tuned_prior"] = g.mae(f, mask)[0]
                rows.append(rec)
            print(seed, name, "done", flush=True)
            pd.DataFrame(rows).to_csv(f"{OUT}/elp_design.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    frame = pd.read_csv(DATA)
    if a.part == "read":
        frame[PROP] = 0.0  # the reading uses the composition list only
    t0 = time.time(); g = Grid4(frame, shuffled=(a.part != "read")); print(f"n={g.n} p={g.p} set-up {time.time() - t0:.0f}s", flush=True)
    {"read": lambda: part_read(g), "rung1": lambda: part_rung1(g), "rung2": lambda: part_rung2(g, a.seeds),
     "design": lambda: part_design(g, a.seeds)}[a.part]()


if __name__ == "__main__":
    main()
