"""Data files of main-text Figures 5 and 6 (figures/fig3_*.dat and figures/fig4_rung*.dat).

    python3 scripts/figure_data.py [output folder]

Reads the selection, replay and network outputs in reports/experiments and writes the tables the
pgfplots sources figures/fig3_design.tex and figures/fig4_neural.tex plot.
"""
from __future__ import annotations

import glob
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXP = ROOT + "/reports/experiments"
OUT = sys.argv[1] if len(sys.argv) > 1 else EXP + "/figures"
STRAT = (("charge", "valence_first"), ("core", "core"), ("designonly", "vopt_ridge"), ("descaware", "vopt_prior"))
NN = (("addbasis", "add_basis"), ("addprior", "add_prior"), ("frozen", "nn_basis"), ("descinit", "nn_desc_init"),
      ("learned", "nn_free"), ("learnedprior", "nn_prior"), ("desccorr", "nn_desc_resid"))


def write(name, frame):
    with open(f"{OUT}/{name}.dat", "w") as fh:
        fh.write(" ".join(frame.columns) + "\n")
        for row in frame.itertuples(index=False):
            fh.write(" ".join(str(v) for v in row) + "\n")


def design():
    r = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(EXP + "/main_*_p*_s*.csv"))], ignore_index=True)
    key = ["grid", "panel", "seed", "coverage", "property"]
    r = r.join(r[r.strategy == "random"].set_index(key).mae_lap_fixed.rename("rand"), on=key)
    r["rel"] = 100 * (r.mae_lap_fixed / r.rand - 1)
    t = r.groupby(["grid", "property", "strategy", "coverage"]).rel.median()
    for grid in ("castelli", "emery"):
        for prop, short in (("heat_of_formation", "fe"), ("volume_per_fu", "vol")):
            covs = sorted(t.loc[grid, prop, "random"].index)
            rows = [{"cov": int(round(100 * c)), **{col: round(float(t.loc[grid, prop, s, c]), 2) for col, s in STRAT}}
                    for c in covs]
            write(f"fig3_{grid}_{short}", pd.DataFrame(rows))
    rep = pd.read_csv(EXP + "/mp_replay.csv")
    rep = rep[(rep.part == "replay") & (rep.seed == 0)].set_index(["strategy", "n_computed"])["heat_of_formation|prior"]
    ns = sorted(rep.loc["mp_order"].index)
    write("fig3_mp", pd.DataFrame([{"n": n, **{col: round(float(rep.loc[s, n]), 4) for col, s in
                                                (("mp", "mp_order"), ("random", "random"), ("descaware", "vopt_prior"))}}
                                   for n in ns]))


def rel(g, model):
    return round(100 * float((g[model] / g.add_free - 1).median()), 2)


def neural():
    rows = []
    for grid in ("castelli", "emery"):
        r = pd.read_csv(f"{EXP}/nn_{grid}_block.csv")
        for prop in ("heat_of_formation", "volume_per_fu"):
            rows.append({col: rel(r[r.property == prop], m) for col, m in NN})
    write("fig4_rung1", pd.DataFrame([{"x": i, **v} for i, v in enumerate(rows)]))
    r = pd.read_csv(EXP + "/nn_castelli_sweep.csv")
    r["cov"] = r.design.str.extract(r"cov([0-9.]+)").astype(float)
    g = r[r.property == "heat_of_formation"]
    rows = []
    for pos, c in enumerate(sorted(g["cov"].unique())):
        gc = g[g["cov"] == c]
        rows.append({"cov": int(round(100 * c)), "pos": pos, **{col: rel(gc, m) for col, m in NN[1:]}})
    write("fig4_rung2", pd.DataFrame(rows))
    r = pd.read_csv(EXP + "/nnl_castelli_loeo.csv")
    write("fig4_rung3", pd.DataFrame([{"x": i, **{col: rel(r[r.property == prop], m) for col, m in NN}}
                                      for i, prop in enumerate(("heat_of_formation", "volume_per_fu"))]))


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    design()
    neural()
    print("figure data written to", OUT)
