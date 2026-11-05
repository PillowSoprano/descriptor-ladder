"""SI tables for the ranked list of uncomputed Materials Project perovskites (mp_next.py outputs)."""
from __future__ import annotations

import os
import re

import pandas as pd

W = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.dirname(W) + "/reports/experiments/si_tables"
os.makedirs(OUT, exist_ok=True)


def tex_formula(f):
    return re.sub(r"(\d+)", r"$_{\1}$", f)


log = open(os.path.dirname(W) + "/reports/experiments/mp_next_log.txt").read()
N_COMP = int(re.search(r"computed (\d+), uncomputed candidates (\d+)", log).group(1))
N_CAND = int(re.search(r"computed (\d+), uncomputed candidates (\d+)", log).group(2))
v = pd.read_csv(os.path.dirname(W) + "/reports/experiments/mp_next_variance.csv")
rows = []
for _, r in v.iterrows():
    pc = lambda x: f"{100 * x / r.V0:.1f}"  # noqa: E731
    rows.append(f"{int(r.k)} & {pc(r.rule)} & {pc(r.random_mean)} ({pc(r.random_max)}) & {pc(r.cb_random_mean)} ({pc(r.cb_random_max)})\\\\")
open(OUT + "/tab_mp_next_var.tex", "w").write(r"""\begin{table}[H]
\centering
\small
\begin{tabular}{rrrr}
\toprule
compositions added & descriptor-aware rule & random & random, charge-balanced\\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\caption{Share (\%) of the summed posterior variance of all substitution responses of the target compositions that is removed by adding compositions to the """ + f"{N_COMP:,}" + r""" the database has computed. Random columns: mean (maximum) over ten draws from the """ + f"{N_CAND:,}" + r""" uncomputed target compositions, or from the charge-balanced ones among them. No property value enters.}
\label{tab:si-mp-next-var}
\end{table}
""")

d = pd.read_csv(os.path.dirname(W) + "/reports/experiments/mp_next_ranked.csv")


def code(r):
    c = ""
    if r.AB_pair_in_MP == 0:
        c += "P"
    if not r.A_with_X_in_MP:
        c += "A"
    if not r.B_with_X_in_MP:
        c += "B"
    if r.charge_balanced:
        c += "c"
    return c or "--"


d["code"] = d.apply(code, axis=1)


def block_table(lo, hi, label, first):
    part = d[(d["rank"] >= lo) & (d["rank"] <= hi)].reset_index(drop=True)
    half = (len(part) + 1) // 2
    lines = []
    for i in range(half):
        cells = []
        for j in (i, i + half):
            if j < len(part):
                r = part.iloc[j]
                cells += [str(int(r["rank"])), tex_formula(r.formula), r.code]
            else:
                cells += ["", "", ""]
        lines.append(" & ".join(cells) + "\\\\")
    cap = ("The first 100 uncomputed Materials Project perovskites in the order of the descriptor-aware rule, started from the " + f"{N_COMP:,}" + " computed compositions. Code: P, the A--B pair occurs in no computed composition; A or B, that element has not been computed with this anion; c, charge-balanced in common oxidation states. The list with each composition's share of the removed variance and its tolerance and octahedral factors is in the code release."
           if first else "Ranks 101 to 200, as in Table~\\ref{tab:si-mp-next-1}.")
    return (r"""\begin{table}[H]
\centering
\scriptsize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{rll@{\hspace{2.5em}}rll}
\toprule
rank & composition & code & rank & composition & code\\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\caption{""" + cap + "}\n\\label{" + label + "}\n\\end{table}\n")


open(OUT + "/tab_mp_next_1.tex", "w").write(block_table(1, 100, "tab:si-mp-next-1", True))
open(OUT + "/tab_mp_next_2.tex", "w").write(block_table(101, 200, "tab:si-mp-next-2", False))
top = d.head(200)
print("pairs new:", int((top.AB_pair_in_MP == 0).sum()), "A-X new:", int((~top.A_with_X_in_MP).sum()),
      "B-X new:", int((~top.B_with_X_in_MP).sum()), "charge-balanced:", int(top.charge_balanced.sum()))
print(top.X.value_counts().to_string())
print("cumulative share at 200:", float(top.cumulative_share.iloc[-1]))
