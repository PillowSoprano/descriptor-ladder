"""LaTeX tables for the new Supporting Information sections, generated from the result files."""
from __future__ import annotations

import glob
import os
import sys

import numpy as np
import pandas as pd

W = os.path.dirname(os.path.abspath(__file__))
O = os.path.dirname(W) + "/reports/experiments"
DST = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(W) + "/reports/experiments/si_tables"
os.makedirs(DST, exist_ok=True)
STRAT = [("valence_first", "charge-bal.\\ first"), ("core", "core"), ("maximin", "maximin"), ("balanced", "balanced"),
         ("vopt_ridge", "design-only"), ("vopt_prior", "descr.-aware")]
FITS = [("mae_lap_fixed", "prior, weight 0.1"), ("mae_ridge", "tuned ridge"), ("mae_laplacian", "tuned prior")]
PROPN = {"heat_of_formation": "formation energy", "volume_per_fu": "volume"}
GRIDN = {"castelli": "Castelli", "emery": "Emery--Wolverton"}
out = {}


def pct(v, sign=True, nd=1):
    if pd.isna(v):
        return "--"
    if abs(v) < 0.5 * 10 ** (-nd):
        return f"{0:.{nd}f}"
    s = f"{v:+.{nd}f}" if sign else f"{v:.{nd}f}"
    return s.replace("-", "$-$") if s.startswith("-") else s


def need(n, e, target):
    e = np.minimum.accumulate(e)
    target = target * (1 + 1e-9)
    if e[0] <= target:
        return n[0]
    if e[-1] > target:
        return np.nan
    j = int(np.argmax(e <= target))
    t = (np.log(target) - np.log(e[j - 1])) / (np.log(e[j]) - np.log(e[j - 1]))
    return float(np.exp(np.log(n[j - 1]) + t * (np.log(n[j]) - np.log(n[j - 1]))))


def savings(r, col, cov, keys):
    rows = []
    for k, g in r.groupby(keys):
        rnd = g[g.strategy == "random"].sort_values("n_computed")
        row = rnd[np.isclose(rnd.coverage, cov)]
        if row.empty:
            continue
        target, n0 = float(row[col].iloc[0]), float(row.n_computed.iloc[0])
        for s, gs in g.groupby("strategy"):
            gs = gs.sort_values("n_computed")
            rows.append({**dict(zip(keys, k)), "strategy": s,
                         "saving": 100 * (1 - need(gs.n_computed.to_numpy(float), gs[col].to_numpy(float), target) / n0)})
    return pd.DataFrame(rows)


# ---------------- design on the perovskite subgrids ----------------
d = pd.concat([pd.read_csv(f) for f in glob.glob(O + "/main_*_p*_s*.csv")], ignore_index=True)
key = ["grid", "panel", "seed", "coverage", "property"]
L = []
for col, fname in FITS:
    base = d[d.strategy == "random"].set_index(key)[col]
    dd = d.join(base.rename("rnd"), on=key)
    dd["rel"] = 100 * (dd[col] / dd.rnd - 1)
    out[f"rel_{col}"] = dd.groupby(["grid", "property", "strategy", "coverage"]).rel.median()

t = out["rel_mae_lap_fixed"]
L.append("\\begin{table}[H]\n\\centering\n\\scriptsize\n\\setlength{\\tabcolsep}{3.5pt}\n\\begin{tabular}{llr" + "r" * len(STRAT) + "}\n\\toprule")
L.append("grid & property & coverage & " + " & ".join(n for _, n in STRAT) + "\\\\\n\\midrule")
for grid in ("castelli", "emery"):
    for prop in PROPN:
        for i, cov in enumerate((0.05, 0.10, 0.20, 0.30, 0.50, 0.60)):
            cells = [pct(t.get((grid, prop, s, cov), np.nan)) for s, _ in STRAT]
            L.append(f"{GRIDN[grid] if i == 0 and prop == 'heat_of_formation' else ''} & {PROPN[prop] if i == 0 else ''} & {cov:.0%}".replace("%", "\\%") + " & " + " & ".join(cells) + "\\\\")
        L.append("\\addlinespace")
L[-1] = "\\bottomrule\n\\end{tabular}"
L.append("\\caption{Error of held-out substitution responses relative to random selection of the same number of compositions (\\%), with the similarity prior at weight 0.1 fitted to every design. Medians over seven subgrids and three seeds per grid; negative values favour the strategy. Charge-balanced first and core and periphery imitate chemical preference; maximin spreads compositions in descriptor space; balanced computes each element as often as the others; the two rules are defined in the Methods of the main text.}\n\\label{tab:si-design-rel}\n\\end{table}")
out["tab_design_rel"] = "\n".join(L)

L = ["\\begin{table}[H]\n\\centering\n\\scriptsize\n\\setlength{\\tabcolsep}{3.5pt}\n\\begin{tabular}{lllr" + "r" * len(STRAT) + "}\n\\toprule",
     "fit & grid & property & target & " + " & ".join(n for _, n in STRAT) + "\\\\\n\\midrule"]
for col, fname in FITS:
    first = True
    for grid in ("castelli", "emery"):
        for prop in PROPN:
            for cov in (0.10, 0.20):
                s = savings(d[(d.grid == grid) & (d.property == prop)], col, cov, ["panel", "seed"])
                med = s.groupby("strategy").saving.median()
                cells = [pct(med.get(k, np.nan), nd=0) for k, _ in STRAT]
                L.append(f"{fname if first else ''} & {GRIDN[grid]} & {PROPN[prop]} & {cov:.0%}".replace("%", "\\%") + " & " + " & ".join(cells) + "\\\\")
                first = False
    L.append("\\addlinespace")
L[-1] = "\\bottomrule\n\\end{tabular}"
L.append("\\caption{Calculations saved (\\%) to reach the error that random selection reaches at the target coverage; negative values are extra calculations. Medians over seven subgrids and three seeds. The number of compositions a strategy needs is read where its error curve, interpolated linearly in logarithmic error against logarithmic number of compositions, reaches the target.}\n\\label{tab:si-design-save}\n\\end{table}")
out["tab_design_save"] = "\n".join(L)

L = ["\\begin{table}[H]\n\\centering\n\\small\n\\begin{tabular}{lllrr}\n\\toprule",
     "fit & grid & property & median difference (\\%) & descriptor-aware lower\\\\\n\\midrule"]
for col, fname in FITS:
    first = True
    for grid in ("castelli", "emery"):
        for prop in PROPN:
            g = d[(d.grid == grid) & (d.property == prop)]
            p = g.pivot_table(index=["panel", "seed", "coverage"], columns="strategy", values=col)
            diff = 100 * (p.vopt_prior / p.vopt_ridge - 1)
            L.append(f"{fname if first else ''} & {GRIDN[grid]} & {PROPN[prop]} & {pct(diff.median())} & {int((diff < 0).sum())} of {len(diff)}\\\\")
            first = False
    L.append("\\addlinespace")
L[-1] = "\\bottomrule\n\\end{tabular}"
L.append("\\caption{The descriptor-aware rule against the design-only rule, paired within subgrid, seed and coverage (eight coverages from 5 to 60\\%). Negative differences favour the descriptor-aware rule.}\n\\label{tab:si-design-pair}\n\\end{table}")
out["tab_design_pair"] = "\n".join(L)

# ---------------- peak under efficient designs ----------------
pk = pd.read_csv(O + "/peak_dense.csv")
ps = [("random", "random"), ("balanced", "balanced"), ("maximin", "maximin"), ("vopt_ridge", "design-only"), ("vopt_prior", "descr.-aware")]
L = ["\\begin{table}[H]\n\\centering\n\\small\n\\begin{tabular}{lr" + "r" * len(ps) + "}\n\\toprule",
     "property & $n/p$ & " + " & ".join(n for _, n in ps) + "\\\\\n\\midrule"]
for prop in PROPN:
    t = pk[pk.property == prop].pivot_table(index="n_over_p", columns="strategy", values="mae_minnorm", aggfunc="median")
    tt = pk[pk.property == prop].pivot_table(index="n_over_p", columns="strategy", values="mae_ridge", aggfunc="median")
    nd = 3 if prop == "heat_of_formation" else 2
    for i, r in enumerate(t.index):
        L.append(f"{PROPN[prop] if i == 0 else ''} & {r:.1f} & " + " & ".join(f"{t.loc[r, s]:.{nd}f}" for s, _ in ps) + "\\\\")
    L.append(f" & tuned, 1.0 & " + " & ".join(f"{tt.loc[1.0, s]:.{nd}f}" for s, _ in ps) + "\\\\\n\\addlinespace")
L[-1] = L[-1].replace("\\\\\n\\addlinespace", "\\\\")
L.append("\\bottomrule\n\\end{tabular}")
L.append("\\caption{Error of held-out substitution responses of free element effects without a penalty (minimum norm), on budgets around $n=p$ ($p=358$) on the seven Castelli subgrids, three seeds each; formation energy in eV per atom and volume in \\AA$^3$ per formula unit, medians. The last row of each block is the error with a ridge penalty tuned on training compositions at $n=p$. Designs that determine a new comparison with almost every composition are square at $n=p$, where the omitted part of the property is amplified most (Section~\\ref{sec:si-weak}).}\n\\label{tab:si-design-peak}\n\\end{table}")
out["tab_design_peak"] = "\n".join(L)

# ---------------- MP replay and continuation ----------------
mp = pd.read_csv(O + "/mp_replay.csv")
rep = mp[(mp.part == "replay") & (mp.seed == 0)]
ms = [("mp_order", "MP order"), ("mp_shuffled", "MP, shuffled"), ("random", "random"), ("balanced", "balanced"),
      ("vopt_ridge", "design-only"), ("vopt_prior", "descr.-aware")]
L = ["\\begin{table}[H]\n\\centering\n\\small\n\\setlength{\\tabcolsep}{4pt}\n\\begin{tabular}{lr" + "r" * len(ms) + "}\n\\toprule",
     "property & $n$ & " + " & ".join(n for _, n in ms) + "\\\\\n\\midrule"]
for prop, nd in (("heat_of_formation", 3), ("volume_per_fu", 2)):
    col = prop + "|prior"
    t = rep.pivot_table(index="n_computed", columns="strategy", values=col)
    for i, n in enumerate(t.index):
        L.append(f"{PROPN[prop] if i == 0 else ''} & {int(n):,} & ".replace(",", "{,}") + " & ".join(f"{t.loc[n, s]:.{nd}f}" for s, _ in ms) + "\\\\")
    target = float(t.loc[1094, "mp_order"])
    reach = []
    for s, _ in ms:
        g = rep[rep.strategy == s].sort_values("n_computed")
        v = need(g.n_computed.to_numpy(float), g[col].to_numpy(float), target)
        reach.append("--" if pd.isna(v) else f"{v:,.0f}".replace(",", "{,}"))
    L.append(" & to reach MP & " + " & ".join(reach) + "\\\\\n\\addlinespace")
L[-1] = L[-1].replace("\\\\\n\\addlinespace", "\\\\")
L.append("\\bottomrule\n\\end{tabular}")
L.append("\\caption{The Materials Project's ABO$_3$ choices on the complete Emery--Wolverton grid. Error of held-out substitution responses of the similarity prior (weight 0.1) trained on $n$ compositions, scored on a common test set of a quarter of the grid drawn from compositions the database has not computed (formation energy in eV per atom, volume in \\AA$^3$ per formula unit). MP order takes the database's compositions in order of their lowest material identifier; MP, shuffled takes the same compositions in random order. The last row of each block gives the number of compositions at which each strategy reaches the error of all 1,094 database compositions.}\n\\label{tab:si-mp-replay}\n\\end{table}")
out["tab_mp_replay"] = "\n".join(L)

nx = mp[(mp.part == "next") & (mp.seed == 0)]
cs = [("mp_style", "MP habit"), ("random", "random"), ("balanced", "balanced"), ("vopt_ridge", "design-only"), ("vopt_prior", "descr.-aware")]
L = ["\\begin{table}[H]\n\\centering\n\\small\n\\begin{tabular}{lr" + "r" * len(cs) + "}\n\\toprule",
     "property & added & " + " & ".join(n for _, n in cs) + "\\\\\n\\midrule"]
for prop in PROPN:
    col = prop + "|prior"
    base = float(nx[nx.strategy == "mp_only"][col].iloc[0])
    t = nx[nx.strategy != "mp_only"].pivot_table(index="k_added", columns="strategy", values=col)
    for i, k in enumerate(t.index):
        L.append(f"{PROPN[prop] if i == 0 else ''} & {int(k):,} & ".replace(",", "{,}") + " & ".join(pct(100 * (1 - t.loc[k, s] / base)) for s, _ in cs) + "\\\\")
    L.append("\\addlinespace")
L[-1] = "\\bottomrule\n\\end{tabular}"
L.append("\\caption{Continuing from the 1,094 Materials Project compositions: reduction (\\%) of the error of the similarity prior (weight 0.1) when further compositions are added. MP habit chooses new compositions with probability proportional to the product of the numbers of database compositions that contain each of their two elements; the descriptor-aware rule starts from the database's compositions.}\n\\label{tab:si-mp-next}\n\\end{table}")
out["tab_mp_next"] = "\n".join(L)


# ---------------- MP test ----------------
mt = pd.read_csv(O + "/mp_test.csv")
ba = pd.read_csv(O + "/mp_test_basis_all.csv")
L = ["\\begin{table}[H]\n\\centering\n\\small\n\\setlength{\\tabcolsep}{4pt}\n\\begin{tabular}{llrrrrrrr}\n\\toprule",
     "compositions & property & $n_\\mathrm{train}$ & untuned & tuned ridge & prior & basis & prior gain & lower\\\\\n\\midrule"]
for sub, sname in (("oxides", "1{,}101 oxides"), ("all", "1{,}366, all anions")):
    for i, prop in enumerate(("heat_of_formation", "volume_per_fu")):
        g = mt[(mt.subset == sub) & (mt.property == prop)]
        basis = g.mae_basis if sub == "oxides" else ba[ba.property == prop].basis
        gain = 100 * (1 - g.mae_laplacian / g.mae_ridge)
        nd = 3 if prop == "heat_of_formation" else 2
        L.append(f"{sname if i == 0 else ''} & {PROPN[prop]} & {int(g.n_train.median())} & {g.mae_minnorm.median():.{nd}f} & {g.mae_ridge.median():.{nd}f} & {g.mae_laplacian.median():.{nd}f} & {basis.median():.{nd}f} & {gain.median():.0f}\\% ({gain.min():.0f}--{gain.max():.0f}) & {int((gain > 0).sum())}/9\\\\")
L.append("\\bottomrule\n\\end{tabular}")
L.append("\\caption{The Materials Project test: medians over nine holdouts (three folds for each of three seeds) of the error of held-out substitution responses, formation energy in eV per atom and volume in \\AA$^3$ per formula unit. Untuned is free element effects at minimum norm; the prior's gain is over the tuned ridge (median and range), and lower counts holdouts in which the prior has the lower error.}\n\\label{tab:si-mp-test}\n\\end{table}")
out["tab_mp_test"] = "\n".join(L)

# ---------------- elpasolite ----------------
rd = pd.read_csv(O + "/elp_reading.csv").sort_values("coverage")
L = ["\\begin{table}[H]\n\\centering\n\\small\n\\begin{tabular}{rrrrrrr}\n\\toprule",
     "coverage & $n$ & rank & $n/p$ & undetermined & weakly & well\\\\\n\\midrule"]
for _, r in rd.iterrows():
    L.append(f"{r.coverage:.1%} & {int(r.n):,} & {int(r['rank'])} & {r.n / 699:.2f} & {100 * r.undetermined:.0f}\\% & {100 * r.barely:.0f}\\% & {100 * r.many:.0f}\\%\\\\".replace("%", "\\%").replace("\\\\%", "\\%").replace(",", "{,}"))
L.append("\\bottomrule\n\\end{tabular}")
L.append("\\caption{The regimes read off the elpasolite composition list, before any formation energy was used. The pair model has 771 parameters in the sum-to-zero space and 699 identified on the full grid; $n/p$ uses the 699. Comparisons are shares of the 771, labelled by the eigenvalues of $X^\\top X$ as in the Methods of the main text; the 72 comparisons never determined are interactions of an element with itself on two sites, which enter no composition. Random compositions, seed 0.}\n\\label{tab:si-elp-read}\n\\end{table}")
out["tab_elp_read"] = "\n".join(L)

r1 = pd.read_csv(O + "/elp_rung1.csv")
r1["pair"] = r1.design.str.extract(r"block (\S+) k")[0].str.replace("x", "$x_", regex=False)
r1["k"] = r1.design.str.extract(r"k=(\d+)")[0].astype(int)
L = ["\\begin{table}[H]\n\\centering\n\\small\n\\begin{tabular}{llrrrrr}\n\\toprule",
     "blocked sites & $k$ & free effects & tuned ridge & prior & basis & prior lower\\\\\n\\midrule"]
for (pair, k), g in r1.groupby(["design", "k"]).first().reset_index().groupby([r1.design.str.extract(r"block (\S+) k")[0], "k"]):
    pass
for site_pair in ("x1xx2", "x3xx4"):
    for k in (3, 5, 7):
        g = r1[r1.design.str.contains(f"block {site_pair} k={k} ")]
        sp = "$x_1\\times x_2$" if site_pair == "x1xx2" else "$x_3\\times x_4$"
        L.append(f"{sp if k == 3 else ''} & {k} & {g.free.median():.3f} & {g.tuned_ridge.median():.3f} & {g.prior.median():.3f} & {g.basis.median():.3f} & {int((g.prior < g.free).sum())}/3\\\\")
L.append("\\bottomrule\n\\end{tabular}")
L.append("\\caption{Elpasolite block holdouts on the full grid: every composition that combines $k$ of the 12 elements at one site with $k$ at another is hidden. Median error of substitution responses that involve a hidden composition over three replicates, eV per atom; free effects carry ridge penalty $10^{-3}$, the prior weight 0.1, the basis ridge penalty 1.}\n\\label{tab:si-elp-blocks}\n\\end{table}")
out["tab_elp_blocks"] = "\n".join(L)

r2 = pd.read_csv(O + "/elp_rung2.csv")
g2 = r2.groupby("coverage").median(numeric_only=True)
L = ["\\begin{table}[H]\n\\centering\n\\small\n\\begin{tabular}{rrrrrrrr}\n\\toprule",
     "coverage & $n/p$ & untuned & tuned ridge & prior & shuffled & prior gain & shuffled gain\\\\\n\\midrule"]
for cov, r in g2.iterrows():
    gains = r2[r2.coverage == cov]
    gp = (100 * (1 - gains.laplacian / gains.ridge)).median(); gs = (100 * (1 - gains.shuffled / gains.ridge)).median()
    L.append(f"{cov:.1%} & {cov * 11358 / 699:.2f} & {r.minnorm:.3f} & {r.ridge:.3f} & {r.laplacian:.3f} & {r.shuffled:.3f} & {pct(gp)} & {pct(gs)}\\\\".replace("%", "\\%"))
L.append("\\bottomrule\n\\end{tabular}")
L.append("\\caption{Elpasolite coverage sweep: median over three seeds of the error of substitution responses with both compositions hidden (eV per atom), and the gain (\\%) over the tuned ridge of the tuned prior from real and from shuffled descriptors.}\n\\label{tab:si-elp-sweep}\n\\end{table}")
out["tab_elp_sweep"] = "\n".join(L)

ed = pd.read_csv(O + "/elp_design.csv")
es = [("charge_balanced_first", "charge-bal.\\ first"), ("core", "core"), ("design_only", "design-only"), ("descriptor_aware", "descr.-aware")]
L = ["\\begin{table}[H]\n\\centering\n\\small\n\\begin{tabular}{llr" + "r" * len(es) + "}\n\\toprule",
     "fit & & budget & " + " & ".join(n for _, n in es) + "\\\\\n\\midrule"]
for col, fname in (("prior_w01", "prior, weight 0.1"), ("tuned_ridge", "tuned ridge"), ("tuned_prior", "tuned prior")):
    p = ed.pivot_table(index=["seed", "coverage"], columns="strategy", values=col)
    rel = (100 * (p.div(p.random, axis=0) - 1)).groupby(level="coverage").median()
    for i, cov in enumerate(rel.index):
        L.append(f"{fname if i == 0 else ''} & & {cov:.1%} & ".replace("%", "\\%") + " & ".join(pct(rel.loc[cov, s]) for s, _ in es) + "\\\\")
    L.append("\\addlinespace")
L[-1] = "\\bottomrule\n\\end{tabular}"
L.append("\\caption{Elpasolite designs: error relative to random selection of the same number of compositions (\\%), medians over three seeds, on a common test set of a quarter of the grid.}\n\\label{tab:si-elp-design}\n\\end{table}")
out["tab_elp_design"] = "\n".join(L)

# ---------------- neural networks ----------------
mods = [("add_free", "add.\\ free"), ("add_basis", "add.\\ basis"), ("add_prior", "add.\\ prior"), ("nn_basis", "frozen"),
        ("nn_desc_init", "descr.-init."), ("nn_free", "learned"), ("nn_prior", "learned + prior"), ("nn_desc_resid", "descr.\\ + corr.")]
L = ["\\begin{table}[H]\n\\centering\n\\scriptsize\n\\setlength{\\tabcolsep}{3.5pt}\n\\begin{tabular}{ll" + "r" * len(mods) + "}\n\\toprule",
     "grid & property & " + " & ".join(n for _, n in mods) + "\\\\\n\\midrule"]
for grid in ("castelli", "emery"):
    r = pd.read_csv(f"{O}/nn_{grid}_block.csv")
    for i, prop in enumerate(PROPN):
        g = r[r.property == prop]; nd = 3 if prop == "heat_of_formation" else 2
        L.append(f"{GRIDN[grid] if i == 0 else ''} & {PROPN[prop]} & " + " & ".join(f"{g[m].median():.{nd}f}" for m, _ in mods) + "\\\\")
L.append("\\bottomrule\n\\end{tabular}")
L.append("\\caption{The data-rich regime for networks: median error over six block holdouts on each full grid (two at each of three block sizes), responses involving a hidden composition; formation energy in eV per atom, volume in \\AA$^3$ per formula unit. The three additive models are those of the main text (free effects with penalty $10^{-3}$, prior weight 0.1); the five networks differ only in their element embeddings.}\n\\label{tab:si-nn-rung1}\n\\end{table}")
out["tab_nn_rung1"] = "\n".join(L)

r = pd.read_csv(O + "/nn_castelli_sweep.csv")
r["cov"] = r.design.str.extract(r"cov([0-9.]+)").astype(float)
mods2 = [m for m in mods if m[0] != "add_basis"]
L = ["\\begin{table}[H]\n\\centering\n\\scriptsize\n\\setlength{\\tabcolsep}{3.5pt}\n\\begin{tabular}{lr" + "r" * len(mods2) + "}\n\\toprule",
     "property & coverage & " + " & ".join(n for _, n in mods2) + "\\\\\n\\midrule"]
for prop in PROPN:
    g = r[r.property == prop].groupby("cov")[[m for m, _ in mods2]].median(); nd = 3 if prop == "heat_of_formation" else 2
    for i, cov in enumerate(g.index):
        L.append(f"{PROPN[prop] if i == 0 else ''} & {cov:.0%} & ".replace("%", "\\%") + " & ".join(f"{g.loc[cov, m]:.{nd}f}" for m, _ in mods2) + "\\\\")
    L.append("\\addlinespace")
L[-1] = "\\bottomrule\n\\end{tabular}"
L.append("\\caption{The sparse regime for networks: the alphabetical Castelli subgrid at four coverages, two seeds, responses with both compositions hidden, medians. The additive models choose their penalties by the inner selection of the coverage sweep.}\n\\label{tab:si-nn-rung2}\n\\end{table}")
out["tab_nn_rung2"] = "\n".join(L)

r = pd.read_csv(O + "/nnl_castelli_loeo.csv")
r["el"] = r.design.str.replace("loeo-B-", "", regex=False)
L = ["\\begin{table}[H]\n\\centering\n\\scriptsize\n\\setlength{\\tabcolsep}{3.5pt}\n\\begin{tabular}{ll" + "r" * len(mods) + "}\n\\toprule",
     "property & left out & " + " & ".join(n for _, n in mods) + "\\\\\n\\midrule"]
for prop in PROPN:
    g = r[r.property == prop]; nd = 3 if prop == "heat_of_formation" else 2
    for i, (_, row) in enumerate(g.iterrows()):
        L.append(f"{PROPN[prop] if i == 0 else ''} & {row.el} & " + " & ".join(f"{row[m]:.{nd}f}" for m, _ in mods) + "\\\\")
    L.append(" & median & " + " & ".join(f"{g[m].median():.{nd}f}" for m, _ in mods) + "\\\\\n\\addlinespace")
L[-1] = L[-1].replace("\\\\\n\\addlinespace", "\\\\")
L.append("\\bottomrule\n\\end{tabular}")
L.append("\\caption{The cold-start regime for networks: one B-site element left out of the full Castelli grid; error of the substitution responses that involve its compositions.}\n\\label{tab:si-nn-rung3}\n\\end{table}")
out["tab_nn_rung3"] = "\n".join(L)

SHORT = {"tab_design_save", "tab_design_pair", "tab_nn_rung1"}
for k in SHORT:
    out[k] = (out[k].replace("Emery--Wolverton", "E--W").replace("formation energy", "form.\\ energy")
              .replace("prior, weight 0.1", "prior 0.1").replace("\\caption{", "\\caption{E--W, Emery--Wolverton. ", 1))
out["tab_design_pair"] = out["tab_design_pair"].replace("descriptor-aware lower", "aware lower")
out["tab_mp_test"] = out["tab_mp_test"].replace("\\small\n\\setlength{\\tabcolsep}{4pt}", "\\footnotesize\n\\setlength{\\tabcolsep}{3pt}")
for k, v in out.items():
    if k.startswith("tab_"):
        open(f"{DST}/{k}.tex", "w").write(v + "\n")
# numbers used in the main text
rel = out["rel_mae_lap_fixed"]
print("charge-balanced Emery up to 30%:", rel.loc[("emery", slice(None), "valence_first", slice(None))].loc[lambda s: s.index.get_level_values(-1) <= 0.30].round(1).to_dict())
print("Castelli rules at 50-60%:", rel.loc[("castelli", slice(None), ["vopt_ridge", "vopt_prior"], [0.5, 0.6])].round(1).to_dict())
print("written:", sorted(k for k in out if k.startswith("tab_")))
