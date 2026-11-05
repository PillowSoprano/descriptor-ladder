"""Fast linear-Gaussian engine for the descriptor-ladder pair model.

Same model as the paper (intercept, site effects, pair interactions, sum-to-zero constraints),
worked in the identified (constrained) parameter space theta, beta = Q theta. Fits match the
paper's penalised solver as the constraint weight goes to infinity.

Provides: grid setup, tuned fits (ridge / descriptor Laplacian / minimum norm), response scoring,
and design strategies including a label-free greedy V-optimal design under a given prior.
"""
from __future__ import annotations

import os
os.environ.setdefault("DL_REPO", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import sys

import numpy as np
import pandas as pd
import scipy.linalg as sla

REPO = os.environ["DL_REPO"]
sys.path.insert(0, REPO + "/src")
sys.path.insert(0, REPO + "/scripts")

import run_regularization_baselines as mh  # noqa: E402
from prfield.descriptors import elemental as el  # noqa: E402
from prfield.graph.typed_graph import accepted, build_edges  # noqa: E402
from prfield.models import hybrid  # noqa: E402
from prfield.schema import SITES  # noqa: E402

LAMBDA_GRID = mh.LAMBDA_GRID
NUM_RIDGE = 1e-8


class Grid:
    def __init__(self, sub: pd.DataFrame, props=("heat_of_formation", "volume_per_fu")):
        self.sub = sub.reset_index(drop=True)
        self.levels = {s: sorted(self.sub[f"site_{s}"].unique().tolist()) for s in SITES}
        self.desc = {s: el.physical_descriptors(self.levels[s], "element" if s in ("A", "B") else "auto")
                     for s in SITES}
        X, slices = hybrid._design_and_slices(self.sub, self.levels)
        self.slices = slices
        P = X.shape[1]
        C = hybrid._constraints(self.levels, slices, P).toarray()
        Q = sla.null_space(C)                       # P x p, orthonormal
        self.Q = Q
        self.G = np.asarray(X @ Q)                  # n x p reduced design
        self.n, self.p = self.G.shape
        Lfull = mh.metric_matrix(self.desc, self.levels, slices, P)
        D = mh.diagonal_penalty(slices, P, 1.0, 1.0)
        self.pen = {"ridge": Q.T @ np.diag(D) @ Q, "laplacian": Q.T @ Lfull @ Q}
        sh, _ = mh.descriptor_controls(self.desc)
        self.pen["shuffled"] = Q.T @ mh.metric_matrix(sh, self.levels, slices, P) @ Q
        self.id = {sid: i for i, sid in enumerate(self.sub.sample_id)}
        # substitution responses per property (edges as in the paper)
        self.edges = {}
        for prop in props:
            e = accepted(build_edges(self.sub, prop, mh.POLICY)).reset_index(drop=True)
            self.edges[prop] = (e.src.map(self.id).to_numpy(), e.dst.map(self.id).to_numpy(),
                                e.delta.to_numpy(float))
        self.y = {prop: self.sub[prop].to_numpy(float) for prop in props}
        # site index arrays
        self.site_idx = {s: self.sub[f"site_{s}"].map({l: i for i, l in enumerate(self.levels[s])}).to_numpy()
                         for s in SITES}

    # ---------- fitting ----------
    def _solve(self, gram, rhs, pen, lam):
        A = gram + lam * pen
        A[np.diag_indices_from(A)] += NUM_RIDGE
        try:
            return sla.cho_solve(sla.cho_factor(A, lower=True, check_finite=False), rhs, check_finite=False)
        except np.linalg.LinAlgError:
            return np.linalg.lstsq(A, rhs, rcond=None)[0]

    def fit(self, train_idx, prop, kind, lam):
        tr = train_idx[~np.isnan(self.y[prop][train_idx])]
        Gt = self.G[tr]
        gram, rhs = Gt.T @ Gt, Gt.T @ self.y[prop][tr]
        if kind == "minnorm":
            return self._solve(gram, rhs, self.pen["ridge"], 0.0)
        return self._solve(gram, rhs, self.pen[kind], lam)

    def response_mae(self, theta, prop, mask_nodes):
        """MAE over responses whose two compositions both lie in mask_nodes (boolean array)."""
        s, d, delta = self.edges[prop]
        keep = mask_nodes[s] & mask_nodes[d]
        if not keep.any():
            return np.nan, 0
        pred = (self.G[d[keep]] - self.G[s[keep]]) @ theta
        return float(np.mean(np.abs(delta[keep] - pred))), int(keep.sum())

    def tuned_fit(self, train_idx, prop, kind, seed, folds=3, frac=2 / 3):
        """Inner selection as in the paper: random 2/3 of the training compositions, validated on
        responses with both compositions in the inner hold-out; nine penalties."""
        tr = train_idx[~np.isnan(self.y[prop][train_idx])]
        rng = np.random.default_rng(100_000 + 100 * seed)
        losses = np.zeros(len(LAMBDA_GRID))
        nf = 0
        for f in range(folds):
            perm = rng.permutation(len(tr))
            k = int(round(frac * len(tr)))
            itr, ival = tr[perm[:k]], tr[perm[k:]]
            mask = np.zeros(self.n, bool); mask[ival] = True
            s, d, _ = self.edges[prop]
            if not (mask[s] & mask[d]).any():
                continue
            Gt = self.G[itr]; gram, rhs = Gt.T @ Gt, Gt.T @ self.y[prop][itr]
            for li, lam in enumerate(LAMBDA_GRID):
                th = self._solve(gram, rhs, self.pen[kind], lam)
                losses[li] += self.response_mae(th, prop, mask)[0]
            nf += 1
        best = int(np.argmin(losses)) if nf else 0
        lam = LAMBDA_GRID[best]
        return self.fit(train_idx, prop, kind, lam), lam

    # ---------- design ----------
    def target_matrix(self):
        """M = T^T T over all substitution responses of the grid (label-free), via fibers."""
        M = np.zeros((self.p, self.p))
        for s in SITES:
            others = [o for o in SITES if o != s]
            key = self.sub[[f"site_{o}" for o in others]].astype(str).agg("|".join, axis=1)
            for _, idx in self.sub.groupby(key).indices.items():
                if len(idx) < 2:
                    continue
                R = self.G[idx]
                ssum = R.sum(0)
                M += len(idx) * (R.T @ R) - np.outer(ssum, ssum)
        return M

    def vopt_order(self, pool, prior_prec, M, n_pick, sigma2=1.0, rng=None):
        """Greedy V-optimal sequence: each step picks the candidate that most reduces
        tr(M Sigma), Sigma the posterior covariance. Label-free."""
        Sigma = np.linalg.inv(prior_prec)
        Gc = self.G[pool]                          # Nc x p
        A = Sigma @ Gc.T                           # p x Nc
        B = M @ A
        avail = np.ones(len(pool), bool)
        order = []
        for _ in range(min(n_pick, len(pool))):
            num = np.einsum("ij,ij->j", A, B)
            den = sigma2 + np.einsum("ij,ji->i", Gc, A)
            score = num / den
            if rng is not None:
                scale = np.abs(score[avail]).max() if avail.any() else 1.0
                score = score + 1e-12 * scale * rng.random(len(score))
            score = np.where(avail, score, -np.inf)
            j = int(np.argmax(score))
            order.append(pool[j]); avail[j] = False
            w = A[:, j].copy(); c = den[j]
            gw = Gc @ w
            A -= np.outer(w, gw) / c
            B -= np.outer(M @ w, gw) / c
        return np.array(order)

    def balanced_order(self, pool, rng):
        """Each new composition uses the elements computed least often so far (ties random)."""
        counts = {s: np.zeros(len(self.levels[s])) for s in SITES}
        avail = np.ones(len(pool), bool)
        order = []
        idx = {s: self.site_idx[s][pool] for s in SITES}
        for _ in range(len(pool)):
            load = sum(counts[s][idx[s]] for s in SITES if len(self.levels[s]) > 1)
            load = np.where(avail, load + 1e-6 * rng.random(len(pool)), np.inf)
            j = int(np.argmin(load))
            order.append(pool[j]); avail[j] = False
            for s in SITES:
                counts[s][idx[s][j]] += 1
        return np.array(order)

    def maximin_order(self, pool, rng):
        feats = []
        for s in SITES:
            if len(self.levels[s]) < 2:
                continue
            m = np.nan_to_num(np.asarray(self.desc[s].matrix(self.levels[s], allow_missing=True), float))
            z = (m - m.mean(0)) / np.where(m.std(0) > 0, m.std(0), 1.0)
            feats.append(z[self.site_idx[s][pool]])
        F = np.hstack(feats)
        first = int(rng.integers(len(pool)))
        order = [first]
        dist = ((F - F[first]) ** 2).sum(1)
        dist[first] = -1
        for _ in range(len(pool) - 1):
            j = int(np.argmax(dist))
            order.append(j)
            dist = np.minimum(dist, ((F - F[j]) ** 2).sum(1))
            dist[order] = -1
        return pool[np.array(order)]

    def valence_first_order(self, pool, rng, anion_charge):
        from pymatgen.core.periodic_table import Element
        ox = {}
        for e in set(self.sub.site_A) | set(self.sub.site_B):
            ox[e] = [q for q in Element(e).common_oxidation_states if q > 0]
        sub = self.sub.iloc[pool]
        conv = np.array([any(qa + qb == anion_charge[x] for qa in ox[a] for qb in ox[b])
                         for a, b, x in zip(sub.site_A, sub.site_B, sub.site_X)])
        return np.concatenate([rng.permutation(pool[conv]), rng.permutation(pool[~conv])])

    def core_order(self, pool, rng, core_size):
        core = {s: set(rng.choice(self.levels[s], core_size[s], replace=False)) for s in ("A", "B")}
        sub = self.sub.iloc[pool]
        w = np.where(sub.site_A.isin(core["A"]) & sub.site_B.isin(core["B"]), 9.0, 1.0)
        return pool[rng.choice(len(pool), size=len(pool), replace=False, p=w / w.sum())]
