"""SI table for the discovery replay on the complete Emery-Wolverton grid (ew_discovery.py outputs)."""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

W = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.dirname(W) + "/reports/experiments/si_tables"
os.makedirs(OUT, exist_ok=True)
KS = (10, 25, 50, 100, 200)
BUDGETS = (500, 1000)
ORDER = ["random", "charge-balanced first", "dense core", "design-only rule", "descriptor-aware rule"]
N_RULE = 2500

r = pd.read_csv(os.path.dirname(W) + "/reports/experiments/ew_discovery_runs.csv")
med = r.groupby("strategy").median(numeric_only=True)
nseed = r.groupby("strategy").seed.nunique()
base = med.loc["random"]


def r0(v):
    return int(np.floor(v + 0.5))


def fmt_calcs(name, k):
    v = med.loc[name, f"calcs_to_{k}"]
    if np.isnan(v):
        return f"$>${N_RULE:,}"
    af = base[f"calcs_to_{k}"] / v
    return f"{r0(v):,} ({af:.2f})" if name != "random" else f"{r0(v):,}"


rows = []
for name in ORDER:
    cells = [f"{name} ({nseed[name]})"] + [fmt_calcs(name, k) for k in KS]
    cells += [f"{r0(med.loc[name, f'found_at_{b}'])}" for b in BUDGETS]
    rows.append(" & ".join(cells) + "\\\\")

n_stable = int(open(os.path.dirname(W) + "/reports/experiments/ew_discovery_log.txt").read().split("stable ")[1].split(";")[0])
body = r"""\begin{table}[H]
\centering
\small
\setlength{\tabcolsep}{4pt}
\begin{tabular}{lrrrrrrr}
\toprule
 & \multicolumn{5}{c}{calculations to find the first $k$ stable compositions} & \multicolumn{2}{c}{stable found in}\\
\cmidrule(lr){2-6}\cmidrule(lr){7-8}
strategy (orders) & $k=10$ & 25 & 50 & 100 & 200 & 500 & 1,000\\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\caption{Discovery on the complete Emery--Wolverton grid, from no computed composition. Every strategy orders all 5,329 compositions (the two rules their first """ + f"{N_RULE:,}" + r""") without reading a property value; a composition counts as stable if its distance to the convex hull is below 25~meV per atom (""" + f"{n_stable}" + r""" of 5,329). Entries are medians over the orders of each strategy, whose number is given after its name; the two orders of the descriptor-aware rule coincide. In parentheses: the acceleration factor, the calculations random selection needs divided by those of the strategy \cite{rohr2020}. Last two columns: stable compositions among the first 500 and 1,000 compositions of each order.}
\label{tab:si-design-discovery}
\end{table}
"""
open(OUT + "/tab_design_discovery.tex", "w").write(body)
print(med.round(1).to_string())
