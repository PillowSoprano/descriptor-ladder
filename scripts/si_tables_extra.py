"""SI tables for the Matbench section and the element-embedding section."""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

W = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.dirname(W) + "/reports/experiments/si_tables"
os.makedirs(OUT, exist_ok=True)


def tex(name, body):
    with open(f"{OUT}/{name}.tex", "w") as fh:
        fh.write(body)


def esc(s):
    return s.replace("_", r"\_")


# ---------------- Matbench: folds ----------------
cov = pd.read_csv(os.path.dirname(W) + "/reports/experiments/matbench_folds.csv")
rows = []
for _, r in cov.iterrows():
    rows.append(f"{int(r.fold) + 1} & {int(r.n_train):,} & {int(r.n_test):,} & {100 * r.elements_seen:.0f}\\% & {100 * r.AB_seen:.0f}\\% & "
                f"{100 * r.AX_seen:.0f}\\% & {100 * r.BX_seen:.0f}\\% & {r.median_train_with_same_AB:.0f} & {r.n_train / 3322:.2f}\\\\")
tex("tab_matbench_folds", r"""\begin{table}[H]
\centering
\small
\begin{tabular}{rrrrrrrrr}
\toprule
fold & training & test & elements seen & A--B seen & A--X seen & B--X seen & same A--B & $n/p$\\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\caption{The five folds of the Matbench perovskite task. Elements seen: share of test compositions whose three elements or anion sets all occur in the training folds; A--B, A--X and B--X seen: share whose element pair on those two sites occurs in a training composition; same A--B: median number of training compositions that share the test composition's A--B pair; $n/p$: training compositions per identified parameter of the pair model ($p=3{,}322$).}
\label{tab:si-mb-folds}
\end{table}
""")

# ---------------- Matbench: rescoring ----------------
res = pd.read_csv(os.path.dirname(W) + "/reports/experiments/matbench_rescore.csv").sort_values(["abs_mae", "model"])
rows = []
for _, r in res.iterrows():
    rows.append(f"{esc(r.model)} & {r.abs_mae:.4f} & {r.resp_mae:.4f} & {r.ratio:.2f} & {int(r.abs_rank)} & {int(r.resp_rank)}\\\\")
tex("tab_matbench_rescore", r"""\begin{table}[H]
\centering
\small
\begin{tabular}{lrrrrr}
\toprule
submission & absolute error & response error & ratio & rank, absolute & rank, response\\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\caption{The published predictions of every Matbench perovskite submission that reports a prediction for each composition, scored as on the leaderboard (mean absolute error of the formation energy, eV per atom) and on the 204,445 substitution responses whose two compositions lie in the same test fold. The two modnet versions submitted identical predictions. Spearman rank correlation of the two scores: 1.0.}
\label{tab:si-mb-rescore}
\end{table}
""")

# ---------------- embeddings ----------------
SETS = [("descr10", "ten descriptors (main text)", 10), ("magpie", "Magpie, tabulated", 21), ("megnet16", "MEGNet16", 16),
        ("mat2vec", "mat2vec", 200), ("skipatom", "SkipAtom", 200), ("chgnet", "CHGNet", 64), ("mace_mp0", "MACE-MP-0", 128),
        ("orb_v2", "ORB v2", 256), ("sevennet", "SevenNet", 128), ("random200", "random control", 200)]
r1 = pd.read_csv(os.path.dirname(W) + "/reports/experiments/emb_r1.csv")
fe, vo = r1[r1.property == "heat_of_formation"], r1[r1.property == "volume_per_fu"]


def cell(g, col, fmt):
    rel = 100 * float((g[col] / g.free - 1).median())
    lower = int((g[col] < g.free).sum())
    return f"{fmt.format(g[col].median())} & ${rel:+.0f}$\\% & {lower}/{len(g)}"


rows = [f"free element effects & -- & {fe.free.median():.3f} & & & {vo.free.median():.2f} & & \\\\"]
for key, name, dim in SETS:
    rows.append(f"{name} & {dim} & {cell(fe, 'prior_' + key, '{:.3f}')} & {cell(vo, 'prior_' + key, '{:.2f}')}\\\\")
tex("tab_emb_prior", r"""\begin{table}[H]
\centering
\small
\setlength{\tabcolsep}{4pt}
\begin{tabular}{lrrrrrrr}
\toprule
 & & \multicolumn{3}{c}{formation energy} & \multicolumn{3}{c}{volume}\\
\cmidrule(lr){3-5}\cmidrule(lr){6-8}
vectors & dim. & error & change & lower & error & change & lower\\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\caption{Element vectors as a similarity prior on the full Castelli grid: nine block holdouts, three each hiding the compositions that combine 11, 19 or 30 of the 52 A-site elements with as many B-site elements. Error: median over blocks of the mean absolute error of the responses that involve a hidden composition (eV per atom; \AA$^3$ per formula unit). Change: median over blocks of the change relative to free element effects. Lower: blocks in which the prior has the lower error.}
\label{tab:si-emb-prior}
\end{table}
""")

r3 = pd.read_csv(os.path.dirname(W) + "/reports/experiments/emb_r3.csv")
best = r3.loc[r3.groupby(["site", "property", "set"]).mae.idxmin()]
rows = []
for key, name, dim in SETS:
    cells = []
    for prop, fmt in (("heat_of_formation", "{:.3f}"), ("volume_per_fu", "{:.2f}")):
        for site in "AB":
            b = best[(best.site == site) & (best.property == prop) & (best.set == key)].iloc[0]
            cells.append(fmt.format(b.mae) + ("$^\\dagger$" if b["map"] == "linear" else ""))
    rows.append(f"{name} & " + " & ".join(cells) + "\\\\")
tex("tab_emb_map", r"""\begin{table}[H]
\centering
\small
\begin{tabular}{lrrrr}
\toprule
 & \multicolumn{2}{c}{formation energy} & \multicolumn{2}{c}{volume}\\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}
vectors & A site & B site & A site & B site\\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\caption{Element vectors as a map for an element never computed: mean absolute error in predicting the exact main effect of each of the 52 A-site or B-site elements of the full Castelli grid from the effects of the other 51 (eV per atom; \AA$^3$ per formula unit). Each entry is the better of a linear ridge map and a radial-kernel ridge map, with penalties chosen by leave-one-out inside the 51 training elements; $^\dagger$ marks the linear map.}
\label{tab:si-emb-map}
\end{table}
""")
print("written")
