import os, sys
os.environ.setdefault("DL_REPO", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.environ["DL_REPO"] + "/src"); sys.path.insert(0, os.environ["DL_REPO"] + "/scripts")
os.chdir(os.environ["DL_REPO"])
import numpy as np, pandas as pd
import run_mp_test as T, run_regularization_baselines as mh
from prfield.descriptors import elemental as el
from prfield.descriptors.elemental import ElementalDescriptors
from prfield.graph.typed_graph import accepted, build_edges
from prfield.models.baselines import NodeModel
from prfield.schema import SITES
sub = T.load_frame().reset_index(drop=True)
levels = {s: sorted(sub[f"site_{s}"].unique().tolist()) for s in SITES}
desc = {}
for s in SITES:
    d = el.physical_descriptors(levels[s], "element" if s in ("A", "B") else "auto")
    f = d.frame.copy(); miss = f.columns[f.isna().any()].tolist()
    if miss: print(s, "filled", {c: f.index[f[c].isna()].tolist() for c in miss})
    desc[s] = ElementalDescriptors(site=s, frame=f.fillna(f.mean()), kind=d.kind)
ids = {sid: i for i, sid in enumerate(sub.sample_id)}
res = pd.read_csv(os.environ.get("DL_OUT", "reports/experiments") + "/mp_test.csv")
rows = []
for prop in ("volume_per_fu", "heat_of_formation"):
    e = accepted(build_edges(sub, prop, mh.POLICY)).reset_index(drop=True)
    s_, d_, delta = e.src.map(ids).to_numpy(), e.dst.map(ids).to_numpy(), e.delta.to_numpy(float)
    for seed in (0, 1, 2):
        folds = np.array_split(np.random.default_rng(seed).permutation(len(sub)), 3)
        for fi, test in enumerate(folds):
            mask = np.zeros(len(sub), bool); mask[test] = True
            tr = sub.iloc[np.flatnonzero(~mask)].dropna(subset=[prop])
            f = np.asarray(NodeModel(desc, prop, interactions=True).fit(tr).predict_node(sub), float)
            keep = mask[s_] & mask[d_]
            b = float(np.mean(np.abs(delta[keep] - (f[d_] - f[s_])[keep])))
            ref = res[(res.subset == "all") & (res.property == prop) & (res.seed == seed) & (res.fold == fi)].iloc[0]
            rows.append({"property": prop, "seed": seed, "fold": fi, "basis": b, "prior": ref.mae_laplacian, "n_test": int(keep.sum()), "n_test_ref": int(ref.n_test)})
r = pd.DataFrame(rows); r.to_csv(os.environ.get("DL_OUT", "reports/experiments") + "/mp_test_basis_all.csv", index=False)
for prop, g in r.groupby("property"):
    print(prop, "basis median %.4f, prior median %.4f, basis worse %d/%d, test sizes match %s" % (g.basis.median(), g.prior.median(), (g.basis > g.prior).sum(), len(g), bool((g.n_test == g.n_test_ref).all())))
