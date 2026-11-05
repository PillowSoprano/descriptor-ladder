"""SI tables for ion units (exp_a4_ion_panels.py, exp_a5_ion_thr.py, exp_a6_noprior.py outputs)."""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

W = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.dirname(W) + "/reports/experiments/si_tables"
os.makedirs(OUT, exist_ok=True)
a4 = pd.read_csv(os.path.dirname(W) + "/reports/experiments/exp_a4_ion_panels.csv")
a5 = pd.read_csv(os.path.dirname(W) + "/reports/experiments/exp_a5_ion_thr.csv")
a6 = pd.read_csv(os.path.dirname(W) + "/reports/experiments/exp_a6_noprior.csv")
PROPS = (("magmom", "magnetic moment"), ("heat_of_formation", "formation energy"))


def pc(x):
    return "0.0" if abs(x) < 0.05 else f"${x:+.1f}$"


# ---- 3d subgrid, by coverage ----
d4 = a4[a4.grid == "3d-rich"].groupby(["prop", "cov"])[["err_elem", "err_ion", "rf", "rf_ion"]].median()
d5 = a5[a5.grid == "3d-rich"].groupby(["prop", "cov"])[["err_elem", "err_evid5", "n_split5"]].median()
d6 = a6[a6.grid == "3d-rich"].groupby(["prop", "cov"])[["err_elem", "ridge_only"]].median()
rows = []
for prop, pname in PROPS:
    for i, cov in enumerate((0.05, 0.1, 0.2, 0.4, 0.6)):
        e0 = d4.loc[(prop, cov), "err_elem"]
        cells = [pname if i == 0 else "", f"{int(100 * cov)}", f"{e0:.3f}",
                 pc(100 * (d4.loc[(prop, cov), "err_ion"] / e0 - 1)),
                 pc(100 * (d6.loc[(prop, cov), "ridge_only"] / d6.loc[(prop, cov), "err_elem"] - 1)),
                 pc(100 * (d5.loc[(prop, cov), "err_evid5"] / d5.loc[(prop, cov), "err_elem"] - 1)),
                 f"{d5.loc[(prop, cov), 'n_split5']:.0f}",
                 f"{d4.loc[(prop, cov), 'rf']:.3f}", f"{d4.loc[(prop, cov), 'rf_ion']:.3f}"]
        rows.append(" & ".join(cells) + "\\\\")
    rows.append("\\addlinespace")
open(OUT + "/tab_ion_3d.tex", "w").write(r"""\begin{table}[H]
\centering
\small
\setlength{\tabcolsep}{4pt}
\begin{tabular}{lrrrrrrrr}
\toprule
 & & element unit & \multicolumn{4}{c}{ion unit, change (\%)} & \multicolumn{2}{c}{random forest}\\
\cmidrule(lr){4-7}\cmidrule(lr){8-9}
property & coverage (\%) & error & linked prior & weak prior & selected & split & descriptors & with state\\
\midrule
""" + "\n".join(rows[:-1]) + r"""
\bottomrule
\end{tabular}
\caption{Ion units on the subgrid of common A-site cations and 3d and early transition metals. Error: median over three seeds of the mean absolute error of held-out substitution responses under the element unit with the similarity prior ($\mu_{\mathrm B}$; eV per atom). Ion unit: change of that error when every B-site element is split into its ions, under the linking prior of the Methods or under a weak independent prior ($0.01\,I$), and when only the elements selected by the marginal likelihood are split; split: median number of elements selected. Random forest: its error on the same responses with the descriptors of the three sites, and with the B-site oxidation state added as an input.}
\label{tab:si-ion-3d}
\end{table}
""")

# ---- seven subgrids ----
names = [g for g in a5.grid.unique() if g != "3d-rich"]
m5 = a5.groupby(["prop", "grid", "cov"])[["err_elem", "err_ion", "err_evid5"]].median()
rows = []
for g in names:
    cells = [g]
    for prop, _ in PROPS:
        for cov in (0.2, 0.6):
            r = m5.loc[(prop, g, cov)]
            cells += [pc(100 * (r.err_ion / r.err_elem - 1)), pc(100 * (r.err_evid5 / r.err_elem - 1))]
    rows.append(" & ".join(cells) + "\\\\")
open(OUT + "/tab_ion_panels.tex", "w").write(r"""\begin{table}[H]
\centering
\small
\setlength{\tabcolsep}{4pt}
\begin{tabular}{lrrrrrrrr}
\toprule
 & \multicolumn{4}{c}{magnetic moment} & \multicolumn{4}{c}{formation energy}\\
\cmidrule(lr){2-5}\cmidrule(lr){6-9}
 & \multicolumn{2}{c}{20\% coverage} & \multicolumn{2}{c}{60\% coverage} & \multicolumn{2}{c}{20\% coverage} & \multicolumn{2}{c}{60\% coverage}\\
subgrid & all & selected & all & selected & all & selected & all & selected\\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\caption{Ion units on the seven Castelli subgrids of the coverage sweeps: change (\%) of the error of held-out substitution responses relative to the element unit, when every B-site element is split into its ions (all) and when only the elements selected by the marginal likelihood are split (selected). Medians over three seeds.}
\label{tab:si-ion-panels}
\end{table}
""")
m5all = 100 * (m5.err_ion / m5.err_elem - 1)
m5sel = 100 * (m5.err_evid5 / m5.err_elem - 1)
sub7 = m5all.drop("3d-rich", level="grid")
print("seven subgrids all-ion: positive", int((sub7 > 0).sum()), "of", len(sub7), "range", sub7.min().round(1), sub7.max().round(1))
s7 = m5sel.drop("3d-rich", level="grid")
print("seven subgrids selected range", s7.min().round(1), s7.max().round(1))
print("written")
