"""Site-token neural model: the three descriptor uses carried over to learned element embeddings.

Each composition is three tokens (A, B, X). Each site has its own embedding table, as the additive
model has its own effects per site. The concatenated embeddings go through a two-layer MLP.

Embedding variants
    basis       e = phi W            frozen descriptors through a trainable linear map (no per-element freedom)
    free        e = E[i]             learnable one-hot embedding
    prior       free + mu tr(E^T L E), L the paper's 3-nearest-neighbour descriptor Laplacian per site
    desc_init   E initialised at phi W0, then free
    desc_resid  e = phi W + R[i],    R with an L2 penalty

Designs: full-grid block holdouts (rung 1), leave-one-B-element-out on the full Castelli grid
(rung 3), and the random coverage sweep on the alphabetical Castelli subgrid (rung 2). The paper's
additive models are fitted on the same designs for reference. Scores: MAE of substitution
responses (touching a hidden composition for blocks and LOEO, both hidden for the sweep).
"""
from __future__ import annotations

import argparse
import os
os.environ.setdefault("DL_REPO", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import engine as E  # noqa: E402

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import optax  # noqa: E402

from prfield.models import hybrid  # noqa: E402
from prfield.models.baselines import NodeModel  # noqa: E402
from prfield.schema import SITES  # noqa: E402

OUT = os.environ.get("DL_OUT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/reports/experiments")
VARIANTS = ("basis", "free", "prior", "desc_init", "desc_resid")
PEN_GRID = (1e-3, 1e-2, 1e-1)
D_EMB, HIDDEN, STEPS, LR, WD = 16, 128, 3000, 3e-3, 1e-5


def site_features(g, train_idx):
    """Standardised descriptor rows (statistics from training elements) and Laplacians per site."""
    phi, lap, idx = {}, {}, {}
    for s in SITES:
        m = np.nan_to_num(np.asarray(g.desc[s].matrix(g.levels[s], allow_missing=True), float))
        seen = np.unique(g.site_idx[s][train_idx])
        mu, sd = m[seen].mean(0), m[seen].std(0)
        phi[s] = jnp.asarray((m - mu) / np.where(sd > 0, sd, 1.0))
        lap[s] = jnp.asarray(hybrid.level_laplacian(g.desc[s], g.levels[s], k=3))
        idx[s] = jnp.asarray(g.site_idx[s])
    return phi, lap, idx


def init_params(key, variant, phi, sizes):
    ks = jax.random.split(key, 12)
    p = {"W1": jax.random.normal(ks[0], (3 * D_EMB, HIDDEN)) / np.sqrt(3 * D_EMB), "b1": jnp.zeros(HIDDEN),
         "W2": jax.random.normal(ks[1], (HIDDEN, HIDDEN)) / np.sqrt(HIDDEN), "b2": jnp.zeros(HIDDEN),
         "W3": jax.random.normal(ks[2], (HIDDEN, 1)) / np.sqrt(HIDDEN), "b3": jnp.zeros(1)}
    for j, s in enumerate(SITES):
        k1, k2 = ks[3 + 2 * j], ks[4 + 2 * j]
        dphi = phi[s].shape[1]
        if variant in ("basis", "desc_resid"):
            p[f"W_{s}"] = jax.random.normal(k1, (dphi, D_EMB)) / np.sqrt(dphi)
        if variant in ("free", "prior"):
            p[f"E_{s}"] = 0.1 * jax.random.normal(k1, (sizes[s], D_EMB))
        if variant == "desc_init":
            p[f"E_{s}"] = phi[s] @ (jax.random.normal(k2, (dphi, D_EMB)) / np.sqrt(dphi))
        if variant == "desc_resid":
            p[f"R_{s}"] = jnp.zeros((sizes[s], D_EMB))
    return p


def embeddings(p, variant, phi):
    out = {}
    for s in SITES:
        if variant == "basis":
            out[s] = phi[s] @ p[f"W_{s}"]
        elif variant == "desc_resid":
            out[s] = phi[s] @ p[f"W_{s}"] + p[f"R_{s}"]
        else:
            out[s] = p[f"E_{s}"]
    return out


def make_fns(variant, phi, lap, idx):
    def forward(p, rows):
        emb = embeddings(p, variant, phi)
        h = jnp.concatenate([emb[s][idx[s][rows]] for s in SITES], axis=1)
        h = jax.nn.silu(h @ p["W1"] + p["b1"])
        h = jax.nn.silu(h @ p["W2"] + p["b2"])
        return (h @ p["W3"] + p["b3"])[:, 0]

    def loss(p, rows, y, pen):
        mse = jnp.mean((forward(p, rows) - y) ** 2)
        reg = WD * (jnp.sum(p["W1"] ** 2) + jnp.sum(p["W2"] ** 2) + jnp.sum(p["W3"] ** 2))
        if variant == "prior":
            reg = reg + pen * sum(jnp.trace(p[f"E_{s}"].T @ lap[s] @ p[f"E_{s}"]) for s in SITES)
        if variant == "desc_resid":
            reg = reg + pen * sum(jnp.sum(p[f"R_{s}"] ** 2) for s in SITES)
        return mse + reg

    return jax.jit(forward), jax.jit(jax.value_and_grad(loss))


def train(g, variant, train_idx, prop, seed, phi, lap, idx):
    y_all = g.y[prop]
    tr = train_idx[~np.isnan(y_all[train_idx])]
    rng = np.random.default_rng(seed)
    perm = rng.permutation(tr)
    nval = max(1, int(0.1 * len(perm)))
    val, fit = perm[:nval], perm[nval:]
    mu, sd = y_all[fit].mean(), y_all[fit].std()
    yf = jnp.asarray((y_all[fit] - mu) / sd); yv = (y_all[val] - mu) / sd
    sizes = {s: len(g.levels[s]) for s in SITES}
    forward, vg = make_fns(variant, phi, lap, idx)
    pens = PEN_GRID if variant in ("prior", "desc_resid") else (0.0,)
    best = (np.inf, None)
    bs = min(512, len(fit))
    for pen in pens:
        p = init_params(jax.random.PRNGKey(seed), variant, phi, sizes)
        opt = optax.adam(LR); st = opt.init(p)

        @jax.jit
        def step(p, st, rows, y):
            l, gr = vg(p, rows, y, pen)
            up, st = opt.update(gr, st, p)
            return optax.apply_updates(p, up), st, l

        fit_j = jnp.asarray(fit)
        local = (np.inf, p)
        for t in range(STEPS):
            b = rng.integers(0, len(fit), bs)
            p, st, _ = step(p, st, fit_j[b], yf[b])
            if (t + 1) % 100 == 0:
                v = float(np.mean((np.asarray(forward(p, jnp.asarray(val))) - yv) ** 2))
                if v < local[0]:
                    local = (v, p)
        if local[0] < best[0]:
            best = (local[0], local[1], pen)
    p = best[1]
    f = np.asarray(forward(p, jnp.arange(g.n))) * sd + mu
    emb = {s: np.asarray(e) for s, e in embeddings(p, variant, phi).items()}
    return f, best[2], emb


def mae(g, f, prop, mask, both):
    s, d, delta = g.edges[prop]
    keep = (mask[s] & mask[d]) if both else (mask[s] | mask[d])
    return float(np.mean(np.abs(delta[keep] - (f[d] - f[s])[keep]))), int(keep.sum())


def additive_refs(g, train_idx, prop, mask, both, tuned):
    out = {}
    G = g.G
    tr = train_idx[~np.isnan(g.y[prop][train_idx])]
    if tuned:
        for kind, name in (("ridge", "add_free"), ("laplacian", "add_prior")):
            th, _ = g.tuned_fit(train_idx, prop, kind, 0)
            out[name] = mae(g, G @ th, prop, mask, both)[0]
    else:
        gram, rhs = G[tr].T @ G[tr], G[tr].T @ g.y[prop][tr]
        th = g._solve(gram, rhs, 1e-3 * g.pen["ridge"], 1.0)
        out["add_free"] = mae(g, G @ th, prop, mask, both)[0]
        th = g._solve(gram, rhs, 1e-3 * g.pen["ridge"] + 0.1 * g.pen["laplacian"], 1.0)
        out["add_prior"] = mae(g, G @ th, prop, mask, both)[0]
    try:
        nm = NodeModel(g.desc, prop, interactions=True).fit(g.sub.iloc[tr])
        out["add_basis"] = mae(g, np.asarray(nm.predict_node(g.sub), float), prop, mask, both)[0]
    except Exception:
        out["add_basis"] = np.nan
    return out


def designs(g, kind, seed):
    """Yield (name, train_idx, hidden_mask, score_both_hidden)."""
    rng = np.random.default_rng(seed)
    if kind == "block":
        n_lv = len(g.levels["A"])
        ks = (11, 19, 30) if n_lv == 52 else (15, 27, 42)
        for k in ks:
            for rep in range(2):
                sa = rng.choice(len(g.levels["A"]), k, replace=False)
                sb = rng.choice(len(g.levels["B"]), k, replace=False)
                hid = np.isin(g.site_idx["A"], sa) & np.isin(g.site_idx["B"], sb)
                yield f"block{k}#{rep}", np.flatnonzero(~hid), hid, False
    elif kind == "loeo":
        for j in range(0, len(g.levels["B"]), 4):
            hid = g.site_idx["B"] == j
            yield f"loeo-B-{g.levels['B'][j]}", np.flatnonzero(~hid), hid, False
    elif kind == "sweep":
        for cov in (0.05, 0.10, 0.20, 0.50):
            for s in (0, 1):
                r = np.random.default_rng(100 * s + 7)
                tr = r.choice(g.n, int(round(cov * g.n)), replace=False)
                hid = np.ones(g.n, bool); hid[tr] = False
                yield f"cov{cov:.2f}#s{s}", tr, hid, True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", default="castelli")
    ap.add_argument("--design", default="block")
    ap.add_argument("--max-designs", type=int, default=99)
    ap.add_argument("--tag", default="nn")
    args = ap.parse_args()
    import run_design as RD
    os.chdir(os.environ["DL_REPO"])
    if args.grid == "castelli":
        frame = pd.read_parquet("data/interim/castelli_raw.parquet").copy()
        if args.design == "sweep":
            import run_regularization_baselines as mh
            _, a, b = mh.panel_definitions(frame)[0]
            frame = frame[frame.site_A.isin(a) & frame.site_B.isin(b)]
    else:
        from emery_grid import load_emery_grid
        frame = load_emery_grid()
    t0 = time.time()
    g = E.Grid(frame.reset_index(drop=True), RD.PROPS)
    print(f"grid {args.grid} n={g.n} p={g.p} set-up {time.time() - t0:.0f}s", flush=True)
    rows, embs = [], {}
    path = f"{OUT}/{args.tag}_{args.grid}_{args.design}.csv"
    for di, (name, tr, hid, both) in enumerate(designs(g, args.design, 0)):
        if di >= args.max_designs:
            break
        phi, lap, idx = site_features(g, tr)
        for prop in RD.PROPS:
            rec = {"grid": args.grid, "design": name, "property": prop, "n_train": len(tr)}
            rec.update(additive_refs(g, tr, prop, hid, both, tuned=(args.design == "sweep")))
            for v in VARIANTS:
                f, pen, emb = train(g, v, tr, prop, 0, phi, lap, idx)
                rec[f"nn_{v}"], rec["n_test"] = mae(g, f, prop, hid, both)
                rec[f"pen_{v}"] = pen
                embs[(name, prop, v)] = emb
            rows.append(rec)
            print(f"{name} {prop} done {time.time() - t0:.0f}s", flush=True)
            pd.DataFrame(rows).to_csv(path, index=False)
    np.save(path.replace(".csv", "_emb.npy"), embs, allow_pickle=True)
    print("all done")


if __name__ == "__main__":
    main()
