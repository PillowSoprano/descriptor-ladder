"""Materials Project's real choices as a design on the complete Emery-Wolverton grid.

Values come from the Emery-Wolverton grid only; the Materials Project supplies which ABO3 oxides
were computed (1,094 inside the 73 x 73 grid) and, through the material-id number, roughly when.

Part 1 (replay): budgets up to 1,094 compositions, chosen by
    mp_order        the Materials Project compositions in order of first material id
    mp_shuffled     the same final set in random order
    random, balanced, vopt_ridge, vopt_prior   chosen from the whole pool
Part 2 (next batch): start from all 1,094 Materials Project compositions and add k more by
    random, mp_style (weighted by how often the MP already uses each element), balanced,
    vopt_ridge, vopt_prior.
The test set is a random 25% of the compositions the Materials Project has not computed, fixed
across strategies. Fits: free effects (minimum norm) and the similarity prior at weight 0.1.
"""
from __future__ import annotations

import argparse
import os
os.environ.setdefault("DL_REPO", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(os.environ["DL_REPO"])

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy.linalg as sla  # noqa: E402

import engine as E  # noqa: E402
import run_regularization_baselines as mh  # noqa: E402
from emery_grid import load_emery_grid  # noqa: E402
from prfield.descriptors import elemental as el  # noqa: E402
from prfield.graph.typed_graph import accepted, build_edges  # noqa: E402
from prfield.models import hybrid  # noqa: E402
from prfield.schema import SITES  # noqa: E402

OUT = os.environ.get("DL_OUT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/reports/experiments")
PROPS = ("heat_of_formation", "volume_per_fu")
REPLAY_BUDGETS = (100, 200, 300, 500, 700, 900, 1094)
NEXT_K = (100, 250, 500, 1000)
PRIOR_W, EPS = 0.1, 1e-3


class FullGrid(E.Grid):
    """Grid set-up without the shuffled control and with a fast target matrix."""

    def __init__(self, sub):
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
        Lfull = mh.metric_matrix(self.desc, self.levels, slices, P)
        D = mh.diagonal_penalty(slices, P, 1.0, 1.0)
        self.pen = {"ridge": (Q * D[:, None]).T @ Q, "laplacian": Q.T @ (Lfull @ Q)}
        del Lfull, Q
        self.id = {sid: i for i, sid in enumerate(self.sub.sample_id)}
        self.edges = {}
        for prop in PROPS:
            e = accepted(build_edges(self.sub, prop, mh.POLICY)).reset_index(drop=True)
            self.edges[prop] = (e.src.map(self.id).to_numpy(), e.dst.map(self.id).to_numpy(),
                                e.delta.to_numpy(float))
        self.y = {prop: self.sub[prop].to_numpy(float) for prop in PROPS}
        self.site_idx = {s: self.sub[f"site_{s}"].map({l: i for i, l in enumerate(self.levels[s])}).to_numpy()
                         for s in SITES}

    def target_matrix(self):
        LG = np.zeros_like(self.G)
        for s in ("A", "B"):
            other = "B" if s == "A" else "A"
            for _, idx in self.sub.groupby(f"site_{other}").indices.items():
                R = self.G[idx]
                LG[idx] += len(idx) * R - R.sum(0)[None, :]
        return self.G.T @ LG


def vopt_from(g, start, pool, kind, M, n_pick, rng):
    """Greedy V-optimal continuation from an already computed set."""
    prec = PRIOR_W * g.pen[kind] + EPS * np.eye(g.p)
    if len(start):
        Gs = g.G[start]
        prec = prec + Gs.T @ Gs
    return g.vopt_order(pool, prec, M, n_pick, rng=rng)


def balanced_from(g, start, pool, n_pick, rng):
    counts = {s: np.bincount(g.site_idx[s][start], minlength=len(g.levels[s])).astype(float) for s in ("A", "B")}
    avail = np.ones(len(pool), bool)
    ia, ib = g.site_idx["A"][pool], g.site_idx["B"][pool]
    order = []
    for _ in range(n_pick):
        load = np.where(avail, counts["A"][ia] + counts["B"][ib] + 1e-6 * rng.random(len(pool)), np.inf)
        j = int(np.argmin(load)); order.append(pool[j]); avail[j] = False
        counts["A"][ia[j]] += 1; counts["B"][ib[j]] += 1
    return np.array(order)


def score_all(g, train, test_mask):
    rec = {}
    for prop in PROPS:
        rec[f"{prop}|minnorm"] = g.response_mae(g.fit(train, prop, "minnorm", 0.0), prop, test_mask)[0]
        rec[f"{prop}|prior"] = g.response_mae(g.fit(train, prop, "laplacian", PRIOR_W), prop, test_mask)[0]
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    grid = load_emery_grid()
    g = FullGrid(grid)
    print(f"setup {time.time() - t0:.0f}s n={g.n} p={g.p}", flush=True)
    M = g.target_matrix()
    print(f"target {time.time() - t0:.0f}s", flush=True)

    mp = pd.read_csv("reports/mp_perovskite_compositions.csv")
    mp = mp[mp.X == "O"].copy()
    mp["idnum"] = mp.material_id.str.replace("mp-", "").astype(int)
    first = mp.groupby(["A", "B"]).idnum.min().reset_index().sort_values("idnum")
    key = {(a, b): i for i, (a, b) in enumerate(zip(g.sub.site_A, g.sub.site_B))}
    mp_order = np.array([key[(a, b)] for a, b in zip(first.A, first.B) if (a, b) in key])
    print("MP compositions inside the grid:", len(mp_order), flush=True)
    in_mp = np.zeros(g.n, bool); in_mp[mp_order] = True

    rows = []
    for seed in args.seeds:
        rng = np.random.default_rng(seed)
        outside = np.flatnonzero(~in_mp)
        test = rng.choice(outside, size=int(round(0.25 * g.n)), replace=False)
        test_mask = np.zeros(g.n, bool); test_mask[test] = True
        pool = np.flatnonzero(~test_mask)
        nmax = max(REPLAY_BUDGETS)
        orders = {"mp_order": mp_order,
                  "mp_shuffled": rng.permutation(mp_order),
                  "random": rng.permutation(pool)[:nmax],
                  "balanced": balanced_from(g, np.array([], int), pool, nmax, rng)}
        for kind, name in (("ridge", "vopt_ridge"), ("laplacian", "vopt_prior")):
            ts = time.time()
            orders[name] = vopt_from(g, np.array([], int), pool, kind, M, nmax, rng)
            print(f"seed {seed} {name} order {time.time() - ts:.0f}s", flush=True)
        for name, order in orders.items():
            for n_b in REPLAY_BUDGETS:
                rec = {"part": "replay", "seed": seed, "strategy": name, "n_computed": n_b,
                       **score_all(g, order[:n_b], test_mask)}
                rows.append(rec)
            print(f"seed {seed} replay {name} done {time.time() - t0:.0f}s", flush=True)
            pd.DataFrame(rows).to_csv(f"{OUT}/mp_replay.csv", index=False)

        # Part 2: next batch from the Materials Project set
        cand = np.flatnonzero(~test_mask & ~in_mp)
        kmax = max(NEXT_K)
        fa = np.bincount(g.site_idx["A"][mp_order], minlength=len(g.levels["A"])) + 1.0
        fb = np.bincount(g.site_idx["B"][mp_order], minlength=len(g.levels["B"])) + 1.0
        w = fa[g.site_idx["A"][cand]] * fb[g.site_idx["B"][cand]]
        nxt = {"random": rng.permutation(cand)[:kmax],
               "mp_style": cand[rng.choice(len(cand), size=kmax, replace=False, p=w / w.sum())],
               "balanced": balanced_from(g, mp_order, cand, kmax, rng)}
        for kind, name in (("ridge", "vopt_ridge"), ("laplacian", "vopt_prior")):
            nxt[name] = vopt_from(g, mp_order, cand, kind, M, kmax, rng)
        base = {"part": "next", "seed": seed, "strategy": "mp_only", "n_computed": len(mp_order), "k_added": 0,
                **score_all(g, mp_order, test_mask)}
        rows.append(base)
        for name, add in nxt.items():
            for k in NEXT_K:
                rows.append({"part": "next", "seed": seed, "strategy": name, "n_computed": len(mp_order) + k,
                             "k_added": k, **score_all(g, np.concatenate([mp_order, add[:k]]), test_mask)})
            print(f"seed {seed} next {name} done {time.time() - t0:.0f}s", flush=True)
            pd.DataFrame(rows).to_csv(f"{OUT}/mp_replay.csv", index=False)
    print(f"all done {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
