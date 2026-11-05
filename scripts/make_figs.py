"""Figures 3 (choosing what to compute) and 4 (neural models across the ladder), with their data tables."""
from __future__ import annotations

import glob
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

W = os.path.dirname(os.path.abspath(__file__))
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(W) + "/reports/experiments/figures"
os.makedirs(OUT, exist_ok=True)

INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
BLUE, AQUA, ORANGE, VIOLET, MAGENTA = "#2a78d6", "#1baf7a", "#eb6834", "#6250d6", "#e87ba4"
GREY_L, GREY_D = "#b9b8b3", "#52514e"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "legend.frameon": False,
                     "pdf.fonttype": 42})


def panel_label(ax, s):
    ax.text(-0.16, 1.04, s, transform=ax.transAxes, fontsize=9, fontweight="bold", color=INK, va="bottom")


# ---------------- Figure 3 ----------------
def design_ratios():
    r = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.dirname(W) + "/reports/experiments/main_*_p*_s*.csv")], ignore_index=True)
    key = ["grid", "panel", "seed", "coverage", "property"]
    base = r[r.strategy == "random"].set_index(key).mae_lap_fixed
    r = r.join(base.rename("rand"), on=key)
    r["rel"] = 100 * (r.mae_lap_fixed / r.rand - 1)
    t = r.groupby(["grid", "property", "strategy", "coverage"]).rel.median().reset_index()
    t.to_csv(OUT + "/fig3_design_ratios.csv", index=False)
    return t


def fig3():
    t = design_ratios()
    rep = pd.read_csv(os.path.dirname(W) + "/reports/experiments/mp_replay.csv")
    rep = rep[(rep.part == "replay") & (rep.seed == 0)]
    rep[["strategy", "n_computed", "heat_of_formation|prior", "volume_per_fu|prior"]].to_csv(
        OUT + "/fig3_mp_replay.csv", index=False)
    lines = [("valence_first", "charge-balanced first", ORANGE, "-"),
             ("core", "core and periphery", ORANGE, (0, (3, 2))),
             ("vopt_ridge", "design-only rule", AQUA, "-"),
             ("vopt_prior", "descriptor-aware rule", BLUE, "-")]
    fig = plt.figure(figsize=(7.2, 4.4))
    gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 1.3], wspace=0.45, hspace=0.6,
                          left=0.095, right=0.97, top=0.84, bottom=0.11)
    cells = [("castelli", "heat_of_formation", "Castelli, formation energy", 0, 0, "a"),
             ("castelli", "volume_per_fu", "Castelli, volume", 0, 1, "b"),
             ("emery", "heat_of_formation", "Emery–Wolverton, formation energy", 1, 0, "c"),
             ("emery", "volume_per_fu", "Emery–Wolverton, volume", 1, 1, "d")]
    for grid, prop, title, i, j, lab in cells:
        ax = fig.add_subplot(gs[i, j])
        ax.axhline(0, color=GREY_D, lw=0.8)
        for s, name, col, ls in lines:
            d = t[(t.grid == grid) & (t.property == prop) & (t.strategy == s)].sort_values("coverage")
            ax.plot(100 * d.coverage, d.rel, color=col, ls=ls, lw=1.6, marker="o", ms=2.6)
        ax.set_xlim(3, 62); ax.set_ylim(-12, 13)
        ax.set_xticks([5, 20, 40, 60]); ax.set_yticks([-10, 0, 10])
        ax.grid(axis="y", color=GRID, lw=0.5); ax.set_axisbelow(True)
        ax.set_title(title, fontsize=7.5, color=INK, loc="left", pad=3)
        if j == 0:
            ax.set_ylabel("error relative to\nrandom selection (%)")
        if i == 1:
            ax.set_xlabel("compositions computed (% of grid)")
        panel_label(ax, lab)
    handles = [plt.Line2D([], [], color=c, ls=ls, lw=1.6) for _, _, c, ls in lines]
    handles = [plt.Line2D([], [], color=GREY_D, lw=0.8)] + handles
    fig.legend(handles, ["random selection (zero line)"] + [n for _, n, _, _ in lines], loc="upper left", ncol=3,
               fontsize=7, bbox_to_anchor=(0.06, 0.995), handlelength=2.2, columnspacing=1.4)
    # MP replay
    ax = fig.add_subplot(gs[:, 2])
    col = "heat_of_formation|prior"
    mp_final = float(rep[(rep.strategy == "mp_order") & (rep.n_computed == 1094)][col].iloc[0])
    for s, name, c in (("mp_order", "Materials\nProject", ORANGE), ("random", "random", GREY_D),
                       ("vopt_prior", "descriptor-\naware rule", BLUE)):
        d = rep[rep.strategy == s].sort_values("n_computed")
        ax.plot(d.n_computed, d[col], color=c, lw=1.6, marker="o", ms=2.6)
        last = d.iloc[-1]
        dy = {"random": 0.006, "vopt_prior": -0.006}.get(s, 0.0)
        ax.text(last.n_computed + 25, last[col] + dy, name, color=INK, fontsize=6.5,
                va={"random": "bottom", "vopt_prior": "top"}.get(s, "center"))
    ax.axhline(mp_final, color=GREY_L, lw=0.8, ls=(0, (2, 2)))

    def reach(s):
        d = rep[rep.strategy == s].sort_values("n_computed")
        n, e = d.n_computed.to_numpy(float), np.minimum.accumulate(d[col].to_numpy(float))
        j = int(np.argmax(e <= mp_final)); t_ = (np.log(mp_final) - np.log(e[j - 1])) / (np.log(e[j]) - np.log(e[j - 1]))
        return float(np.exp(np.log(n[j - 1]) + t_ * (np.log(n[j]) - np.log(n[j - 1]))))
    for s, c, dx, dy in (("vopt_prior", BLUE, -10, -11), ("random", GREY_D, 4, 6)):
        n = reach(s)
        ax.plot([n], [mp_final], marker="o", ms=4.5, mfc="white", mec=c, mew=1.2)
        ax.annotate(f"{n:.0f}", (n, mp_final), xytext=(dx, dy), textcoords="offset points", ha="center",
                    fontsize=6.5, color=INK)
    ax.annotate("1,094", (1094, mp_final), xytext=(0, -11), textcoords="offset points", ha="center",
                fontsize=6.5, color=INK)
    ax.set_xlim(0, 1520); ax.set_xticks([0, 300, 600, 900, 1200])
    ax.set_ylim(0.42, 0.78)
    ax.grid(axis="y", color=GRID, lw=0.5); ax.set_axisbelow(True)
    ax.set_xlabel("compositions computed")
    ax.set_ylabel("error of substitution responses\n(eV per atom)")
    ax.set_title("Materials Project choices,\nEmery–Wolverton formation energy", fontsize=7.5, loc="left", pad=3)
    panel_label(ax, "e")
    fig.savefig(OUT + "/fig3_design.pdf"); fig.savefig(OUT + "/fig3_design.png", dpi=200)
    plt.close(fig)


# ---------------- Figure 4 ----------------
NN = [("nn_basis", "frozen descriptors", BLUE), ("nn_desc_init", "descriptor-initialised", ORANGE),
      ("nn_free", "learned embeddings", AQUA), ("nn_prior", "learned + similarity prior", VIOLET),
      ("nn_desc_resid", "descriptors + corrections", MAGENTA)]
ADD = [("add_basis", "additive, linear basis", GREY_L), ("add_prior", "additive, similarity prior", GREY_D)]


def fig4():
    fig = plt.figure(figsize=(7.2, 3.4))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.55, 1, 1.0], wspace=0.42, left=0.095, right=0.99, top=0.76, bottom=0.2)
    models = ADD + NN
    # (a) rung 1 blocks
    ax = fig.add_subplot(gs[0])
    cells = []
    for grid in ("castelli", "emery"):
        r = pd.read_csv(f"{os.path.dirname(W)}/reports/experiments/nn_{grid}_block.csv")
        for prop, short in (("heat_of_formation", "form. energy"), ("volume_per_fu", "volume")):
            g = r[r.property == prop]
            cells.append(({"castelli": "Castelli", "emery": "Emery–W."}[grid] + "\n" + short,
                          {m: 100 * float((g[m] / g.add_free - 1).median()) for m, _, _ in models}))
    pd.DataFrame([{"cell": c.replace("\n", " "), **v} for c, v in cells]).to_csv(OUT + "/fig4a_rung1.csv", index=False)
    w = 0.11
    for k, (m, name, col) in enumerate(models):
        xs = np.arange(len(cells)) + (k - (len(models) - 1) / 2) * (w + 0.012)
        vals = [v[m] for _, v in cells]
        ax.bar(xs, vals, width=w, color=col, edgecolor="white", linewidth=0.4)
    ax.axhline(0, color=GREY_D, lw=0.8)
    ax.set_xticks(range(len(cells))); ax.set_xticklabels([c for c, _ in cells], fontsize=6.8)
    ax.set_ylim(-40, 70); ax.set_yticks([-40, -20, 0, 20, 40, 60])
    ax.grid(axis="y", color=GRID, lw=0.5); ax.set_axisbelow(True)
    ax.set_ylabel("error relative to additive\nfree element effects (%)")
    ax.set_title("Rung 1: every element computed\nmany times (full grids, block holdouts)", fontsize=7.5, loc="left", pad=3)
    panel_label(ax, "a")
    # (b) rung 2 sweep, formation energy
    ax = fig.add_subplot(gs[1])
    r = pd.read_csv(f"{os.path.dirname(W)}/reports/experiments/nn_castelli_sweep.csv")
    r["cov"] = r.design.str.extract(r"cov([0-9.]+)").astype(float)
    g = r[r.property == "heat_of_formation"].copy()
    rows = []
    for m, name, col in [ADD[1]] + NN:
        d = g.assign(rel=100 * (g[m] / g.add_free - 1)).groupby("cov").rel.median()
        rows += [{"model": m, "coverage": c, "rel": v} for c, v in d.items()]
        pos = [ {0.05: 0, 0.10: 1, 0.20: 2, 0.50: 3}[round(c, 2)] for c in d.index]
        ax.plot(pos, d.values, color=col, lw=1.6 if m != "add_prior" else 2.2, marker="o", ms=2.6)
    pd.DataFrame(rows).to_csv(OUT + "/fig4b_rung2.csv", index=False)
    ax.axhline(0, color=GREY_D, lw=0.8)
    ax.set_xticks([0, 1, 2, 3]); ax.set_xticklabels(["5", "10", "20", "50"]); ax.set_xlim(-0.25, 3.25)
    ax.set_ylim(-24, 16); ax.set_yticks([-20, -10, 0, 10])
    ax.grid(axis="y", color=GRID, lw=0.5); ax.set_axisbelow(True)
    ax.set_xlabel("compositions computed (% of subgrid)")
    ax.set_title("Rung 2: few compositions\nper parameter (formation energy)", fontsize=7.5, loc="left", pad=3)
    panel_label(ax, "b")
    # (c) rung 3 leave-one-element-out
    ax = fig.add_subplot(gs[2])
    r = pd.read_csv(f"{os.path.dirname(W)}/reports/experiments/nnl_castelli_loeo.csv")
    cells = []
    for prop, short in (("heat_of_formation", "formation\nenergy"), ("volume_per_fu", "volume")):
        g = r[r.property == prop]
        cells.append((short, {m: 100 * float((g[m] / g.add_free - 1).median()) for m, _, _ in models}))
    pd.DataFrame([{"cell": c.replace("\n", " "), **v} for c, v in cells]).to_csv(OUT + "/fig4c_rung3.csv", index=False)
    w = 0.1
    for k, (m, name, col) in enumerate(models):
        xs = np.arange(len(cells)) + (k - (len(models) - 1) / 2) * (w + 0.012)
        ax.bar(xs, [v[m] for _, v in cells], width=w, color=col, edgecolor="white", linewidth=0.4)
    ax.axhline(0, color=GREY_D, lw=0.8)
    ax.set_xticks(range(len(cells))); ax.set_xticklabels([c for c, _ in cells], fontsize=6.8)
    ax.set_ylim(-75, 30); ax.set_yticks([-60, -40, -20, 0, 20])
    ax.grid(axis="y", color=GRID, lw=0.5); ax.set_axisbelow(True)
    ax.set_title("Rung 3: an element never\ncomputed (B site left out)", fontsize=7.5, loc="left", pad=3)
    panel_label(ax, "c")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in models]
    fig.legend(handles, [n for _, n, _ in models], loc="upper left", ncol=4, fontsize=6.8,
               bbox_to_anchor=(0.06, 1.0), handlelength=1.1, columnspacing=1.2)
    fig.savefig(OUT + "/fig4_neural.pdf"); fig.savefig(OUT + "/fig4_neural.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    fig3(); fig4(); print("figures written to", OUT)
