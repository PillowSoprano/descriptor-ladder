"""Table S39 replay only (part 1 of run_mp_replay.py), similarity prior at weight 0.1, several test sets.
RNG calls follow run_mp_replay.main exactly, so seed 0 reproduces the stored replay rows."""
import os, sys, time
REPO = sys.argv[1]; OUTCSV = sys.argv[2]; SEEDS = [int(s) for s in sys.argv[3:]]
os.environ["DL_REPO"] = REPO; sys.path.insert(0, REPO + "/scripts"); os.chdir(REPO)
import numpy as np, pandas as pd
import run_mp_replay as R
from emery_grid import load_emery_grid
t0 = time.time(); g = R.FullGrid(load_emery_grid()); M = g.target_matrix()
print(f"setup {time.time()-t0:.0f}s", flush=True)
mp = pd.read_csv("reports/mp_perovskite_compositions.csv"); mp = mp[mp.X == "O"].copy()
mp["idnum"] = mp.material_id.str.replace("mp-", "").astype(int)
first = mp.groupby(["A", "B"]).idnum.min().reset_index().sort_values("idnum")
key = {(a, b): i for i, (a, b) in enumerate(zip(g.sub.site_A, g.sub.site_B))}
mp_order = np.array([key[(a, b)] for a, b in zip(first.A, first.B) if (a, b) in key])
in_mp = np.zeros(g.n, bool); in_mp[mp_order] = True
rows = []
for seed in SEEDS:
    rng = np.random.default_rng(seed)
    outside = np.flatnonzero(~in_mp)
    test = rng.choice(outside, size=int(round(0.25 * g.n)), replace=False)
    test_mask = np.zeros(g.n, bool); test_mask[test] = True
    pool = np.flatnonzero(~test_mask); nmax = max(R.REPLAY_BUDGETS)
    orders = {"mp_order": mp_order, "mp_shuffled": rng.permutation(mp_order),
              "random": rng.permutation(pool)[:nmax],
              "balanced": R.balanced_from(g, np.array([], int), pool, nmax, rng)}
    for kind, name in (("ridge", "vopt_ridge"), ("laplacian", "vopt_prior")):
        ts = time.time(); orders[name] = R.vopt_from(g, np.array([], int), pool, kind, M, nmax, rng)
        print(f"seed {seed} {name} {time.time()-ts:.0f}s", flush=True)
    for name, order in orders.items():
        for nb in R.REPLAY_BUDGETS:
            rec = {"seed": seed, "strategy": name, "n_computed": nb}
            for prop in R.PROPS:
                rec[f"{prop}|prior"] = g.response_mae(g.fit(order[:nb], prop, "laplacian", R.PRIOR_W), prop, test_mask)[0]
            rows.append(rec)
        pd.DataFrame(rows).to_csv(OUTCSV, index=False)
    print(f"seed {seed} done {time.time()-t0:.0f}s", flush=True)
print("all done", flush=True)
