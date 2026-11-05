"""Mini engine for the new-idea prototypes (unit splitting, edge pricing, error forecast).

Model: intercept, site effects A, B, X, pair interactions AB, AX, BX and optionally the three-site
block ABX, with sum-to-zero constraints on every margin, worked in the identified space Q.
Prior precision: eps*I + w*L (descriptor Laplacian, Cartesian-product graphs on interaction
blocks), plus kappa*I on the ABX block (kappa -> inf removes it: the element is the unit).
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
import scipy.linalg as sla

W = os.path.dirname(os.path.abspath(__file__))
REPO = os.environ.setdefault("DL_REPO", os.path.dirname(W))
sys.path.insert(0, REPO + "/src")
sys.path.insert(0, REPO + "/scripts")

from prfield.descriptors import elemental as el  # noqa: E402
from prfield.models import hybrid  # noqa: E402

SITES = ("A", "B", "X")
PAIRS = (("A", "B"), ("A", "X"), ("B", "X"))


def load_castelli():
    f = pd.read_parquet(REPO + "/data/interim/castelli_raw.parquet").copy()
    f["magmom"] = np.abs(pd.to_numeric(f["_magmom"], errors="coerce"))
    return f


class Model:
    def __init__(self, sub, triple=True, k=3):
        self.sub = sub.reset_index(drop=True)
        self.levels = {s: sorted(self.sub[f"site_{s}"].unique().tolist()) for s in SITES}
        self.size = {s: len(self.levels[s]) for s in SITES}
        self.idx = {s: self.sub[f"site_{s}"].map({l: i for i, l in enumerate(self.levels[s])}).to_numpy() for s in SITES}
        desc = {s: el.physical_descriptors(self.levels[s], "element" if s in ("A", "B") else "auto") for s in SITES}
        self.desc = desc
        self.lap = {s: hybrid.level_laplacian(desc[s], self.levels[s], k=k) for s in SITES}
        n = len(self.sub)
        blocks = [("0", 1)] + [(s, self.size[s]) for s in SITES] + [(p, self.size[p[0]] * self.size[p[1]]) for p in PAIRS]
        if triple:
            blocks.append(("ABX", self.size["A"] * self.size["B"] * self.size["X"]))
        self.sl, off = {}, 0
        for name, m in blocks:
            self.sl[name] = slice(off, off + m); off += m
        P = off
        X = np.zeros((n, P))
        X[:, 0] = 1
        for s in SITES:
            X[np.arange(n), self.sl[s].start + self.idx[s]] = 1
        for p in PAIRS:
            a, b = p
            X[np.arange(n), self.sl[p].start + self.idx[a] * self.size[b] + self.idx[b]] = 1
        if triple:
            nb, nx = self.size["B"], self.size["X"]
            X[np.arange(n), self.sl["ABX"].start + (self.idx["A"] * nb + self.idx["B"]) * nx + self.idx["X"]] = 1
        # constraints
        rows = []
        def zero(cols):
            r = np.zeros(P); r[cols] = 1; rows.append(r)
        for s in SITES:
            zero(np.arange(self.sl[s].start, self.sl[s].stop))
        for p in PAIRS:
            a, b = p; na, nb_ = self.size[a], self.size[b]; base = self.sl[p].start
            M = np.arange(na * nb_).reshape(na, nb_) + base
            for i in range(na):
                zero(M[i])
            for j in range(nb_):
                zero(M[:, j])
        if triple:
            na, nb, nx = self.size["A"], self.size["B"], self.size["X"]
            T = np.arange(na * nb * nx).reshape(na, nb, nx) + self.sl["ABX"].start
            for i in range(na):
                for j in range(nb):
                    zero(T[i, j, :])
            for i in range(na):
                for l in range(nx):
                    zero(T[i, :, l])
            for j in range(nb):
                for l in range(nx):
                    zero(T[:, j, l])
        C = np.array(rows)
        self.Q = sla.null_space(C)
        self.G = X @ self.Q
        self.n, self.p = self.G.shape
        self.P = P
        self.triple = triple
        # full-space penalties
        Lfull = np.zeros((P, P))
        for s in SITES:
            Lfull[self.sl[s], self.sl[s]] = self.lap[s]
        for p in PAIRS:
            a, b = p
            Lfull[self.sl[p], self.sl[p]] = np.kron(self.lap[a], np.eye(self.size[b])) + np.kron(np.eye(self.size[a]), self.lap[b])
        if triple:
            LA, LB, LX = self.lap["A"], self.lap["B"], self.lap["X"]
            IA, IB, IX = np.eye(self.size["A"]), np.eye(self.size["B"]), np.eye(self.size["X"])
            Lfull[self.sl["ABX"], self.sl["ABX"]] = (np.kron(np.kron(LA, IB), IX) + np.kron(np.kron(IA, LB), IX)
                                                     + np.kron(np.kron(IA, IB), LX))
        self.Lq = self.Q.T @ Lfull @ self.Q
        mask = np.zeros(P)
        if triple:
            mask[self.sl["ABX"]] = 1
        self.Tq = self.Q.T @ (mask[:, None] * self.Q)          # projector-like penalty on ABX
        self.Iq = np.eye(self.p)

    def prec(self, eps=1e-3, w=0.1, kappa=None, tri_lap=1.0):
        """Prior precision. kappa: extra ridge on the ABX block (None: no extra)."""
        L = self.Lq
        A = eps * self.Iq + w * L
        if self.triple and kappa is not None:
            A = A + kappa * self.Tq
        return A

    def fit(self, tr, y, prec):
        Gt = self.G[tr]
        A = Gt.T @ Gt + prec
        return sla.solve(A, Gt.T @ y[tr], assume_a="pos")

    def responses(self, nodes):
        """All substitution responses (i, j) with both compositions in nodes (index array)."""
        mask = np.zeros(self.n, bool); mask[nodes] = True
        src, dst = [], []
        for s in SITES:
            others = [o for o in SITES if o != s]
            key = self.idx[others[0]] * 1000 + self.idx[others[1]]
            for kv in np.unique(key[nodes]):
                ids = np.where((key == kv) & mask)[0]
                if len(ids) < 2:
                    continue
                ii, jj = np.triu_indices(len(ids), 1)
                src.append(ids[ii]); dst.append(ids[jj])
        return np.concatenate(src), np.concatenate(dst)

    def resp_mae(self, theta, y, pairs):
        s, d = pairs
        pred = (self.G[d] - self.G[s]) @ theta
        return float(np.mean(np.abs((y[d] - y[s]) - pred)))
