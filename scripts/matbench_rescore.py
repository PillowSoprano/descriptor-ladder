"""Matbench perovskites through the ladder.

1. Where the five Matbench folds put each test composition: are its A-B, A-X and B-X pairs, and its
   elements, present in the training folds? Identified-parameter count and n/p of the pair model.
2. Re-score every submission's published per-sample predictions on substitution responses whose two
   compositions lie in the same test fold, and compare with the absolute MAE.
3. The additive models on the same folds (free effects, tuned ridge, tuned similarity prior).
"""
from __future__ import annotations

import glob
import gzip
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

W = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, W)
os.environ.setdefault("DL_REPO", os.path.dirname(W))
R = os.environ["DL_REPO"]
d = pd.read_parquet(R + "/data/interim/castelli_raw.parquet").reset_index(drop=True)
y = d.heat_of_formation.to_numpy(float)
n = len(d)

# folds from the dummy submission (every submission uses the same folds)
dm = json.load(gzip.open(os.path.dirname(W) + "/data/raw/matbench/dummy.json.gz"))["tasks"]["matbench_perovskites"]["results"]
fold = np.full(n, -1)
for f in range(5):
    for k in dm[f"fold_{f}"]["data"]:
        fold[int(k.split("-")[-1]) - 1] = f
assert (fold >= 0).all()

A, B, X = d.site_A.to_numpy(), d.site_B.to_numpy(), d.site_X.to_numpy()
rows = []
for f in range(5):
    tr, te = fold != f, fold == f
    seen = {k: set(zip(*v)) for k, v in {"AB": (A[tr], B[tr]), "AX": (A[tr], X[tr]), "BX": (B[tr], X[tr])}.items()}
    el = {"A": set(A[tr]), "B": set(B[tr]), "X": set(X[tr])}
    ab = np.array([(a, b) in seen["AB"] for a, b in zip(A[te], B[te])])
    ax = np.array([(a, x) in seen["AX"] for a, x in zip(A[te], X[te])])
    bx = np.array([(b, x) in seen["BX"] for b, x in zip(B[te], X[te])])
    # how many training compositions share each pair with the test composition
    cnt = pd.Series(list(zip(A[tr], B[tr]))).value_counts()
    nab = np.array([cnt.get((a, b), 0) for a, b in zip(A[te], B[te])])
    rows.append({"fold": f, "n_train": int(tr.sum()), "n_test": int(te.sum()),
                 "elements_seen": float(np.mean([a in el["A"] and b in el["B"] and x in el["X"] for a, b, x in zip(A[te], B[te], X[te])])),
                 "AB_seen": ab.mean(), "AX_seen": ax.mean(), "BX_seen": bx.mean(), "all_pairs_seen": (ab & ax & bx).mean(),
                 "median_train_with_same_AB": float(np.median(nab))})
cov = pd.DataFrame(rows)
p_id = 1 + 51 + 51 + 6 + 51 * 51 + 51 * 6 + 51 * 6
print("pair model identified parameters:", p_id, "; n/p per fold:", (cov.n_train / p_id).round(2).tolist())
print(cov.round(5).to_string(index=False))

# substitution responses within a test fold
key = {}
src, dst = [], []
for site, others in (("A", ("B", "X")), ("B", ("A", "X")), ("X", ("A", "B"))):
    g = d.groupby([f"site_{o}" for o in others]).indices
    for _, idx in g.items():
        idx = np.asarray(idx)
        for i in range(len(idx)):
            for j in range(i + 1, len(idx)):
                src.append(idx[i]); dst.append(idx[j])
src, dst = np.array(src), np.array(dst)
same = fold[src] == fold[dst]
print("responses:", len(src), "; with both compositions in one test fold:", int(same.sum()))
s_, t_ = src[same], dst[same]
delta = y[t_] - y[s_]

res = []
for fpath in sorted(glob.glob(os.path.dirname(W) + "/data/raw/matbench/*.json.gz")):
    name = os.path.basename(fpath).replace(".json.gz", "")
    tasks = json.load(gzip.open(fpath))["tasks"]
    if "matbench_perovskites" not in tasks:
        continue
    r = tasks["matbench_perovskites"]["results"]
    pred = np.full(n, np.nan)
    for f in range(5):
        for k, v in r[f"fold_{f}"]["data"].items():
            pred[int(k.split("-")[-1]) - 1] = v
    if np.isnan(pred).any():
        continue
    resp = pred[t_] - pred[s_]
    res.append({"model": name, "abs_mae": np.mean(np.abs(pred - y)), "resp_mae": np.mean(np.abs(resp - delta)),
                "resp_mae_A": np.mean(np.abs((resp - delta)[(A[s_] != A[t_])])),
                "resp_mae_B": np.mean(np.abs((resp - delta)[(B[s_] != B[t_])])),
                "resp_mae_X": np.mean(np.abs((resp - delta)[(X[s_] != X[t_])]))})
res = pd.DataFrame(res).sort_values("abs_mae").reset_index(drop=True)
res["abs_rank"] = res.abs_mae.rank().astype(int); res["resp_rank"] = res.resp_mae.rank().astype(int)
res["ratio"] = res.resp_mae / res.abs_mae
print(res.round(4).to_string(index=False))
rho = spearmanr(res.abs_mae, res.resp_mae).correlation
print("Spearman(abs, resp) over", len(res), "submissions:", round(rho, 3))
res.to_csv(os.path.dirname(W) + "/reports/experiments/matbench_rescore.csv", index=False); cov.to_csv(os.path.dirname(W) + "/reports/experiments/matbench_folds.csv", index=False)
np.save(os.path.dirname(W) + "/reports/experiments/matbench_fold.npy", fold)
