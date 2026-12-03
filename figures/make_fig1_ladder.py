"""Write Figure 1 (the ladder) as a standalone TikZ file.

Under each rung a small grid of compositions (rows: B-site elements, columns: A-site elements)
shows which have been computed, so the figure shows the design behind each rung. v2, a plainer
axis layout with numbered markers, is kept as an alternative. Colours follow preamble.tex.

Usage:  python3 make_fig1_ladder.py && tectonic -X compile fig1_ladder.tex
"""

from __future__ import annotations

import numpy as np
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROWS, COLS, CELL = 6, 8, 0.26
TARGET_ROW, TARGET_COL = 2, 5
# element labels for the chemical version: rows are B-site elements, columns A-site elements
B_LABELS = ("Ti", "V", "Cr", "Mn", "Fe", "Co")
A_LABELS = ("Li", "Na", "K", "Ca", "Sr", "Ba", "La", "Y")
# rung 4, real signs of the Mn->Co change in moment (reports/anion_sign_series.csv)
RUNG4_A = ("Ca", "Sr", "Ba", "La")
RUNG4_SIGNS = {"O3": "----", "OFN": "-++-"}

NAMES = ("Subtraction", "Data-rich", "Sparse", "Cold start", "Environment-dependent")

RUNGS = [
    ("Both compositions\\\\computed", "change = subtraction", "No model needed",
     "observed"),
    ("Element computed\\\\many times", "data fix each effect", "Descriptors as a\\\\similarity prior",
     "well determined"),
    ("Few compositions\\\\per parameter", "many pairs never\\\\computed together", "Descriptors fill in\\\\the missing pairs",
     "weakly determined"),
    ("Element never\\\\computed", "only its descriptors\\\\are known", "Descriptors as a\\\\map to the element",
     "undetermined"),
    ("Effect depends on\\\\the surroundings", "one descriptor vector\\\\per element is too coarse",
     "Describe the element\\\\in its context", "unit too coarse"),
]


def pattern(rung: int) -> np.ndarray:
    """1 = computed, 0 = not computed; deterministic per rung."""
    rng = np.random.default_rng(7 + rung)
    density = {0: 0.62, 1: 0.5, 2: 0.17, 3: 0.5, 4: 0.5}[rung]
    g = (rng.random((ROWS, COLS)) < density).astype(int)
    if rung == 0:
        g[TARGET_ROW, 3] = g[TARGET_ROW, 4] = 1
    if rung == 1:
        g[TARGET_ROW, :] = 1
        g[TARGET_ROW, TARGET_COL] = 0
    if rung == 2:
        g[TARGET_ROW, TARGET_COL] = 0
    if rung in (3, 4):
        g[TARGET_ROW, :] = 0
    return g


def grid_tikz(rung: int, x0: float, y0: float, chem: bool = False) -> str:
    """Grid with its top-left corner at (x0, y0)."""
    g, out = pattern(rung), []
    if chem and rung == 0:
        for r, el in enumerate(B_LABELS):
            out.append(f"\\node[font=\\tiny, anchor=east, inner sep=1pt] at ({x0:.3f},{y0 - (r + 0.5) * CELL:.3f}) {{{el}}};")
        for c, el in enumerate(A_LABELS):
            out.append(f"\\node[font=\\tiny, anchor=west, rotate=90, inner sep=1pt] at ({x0 + (c + 0.5) * CELL:.3f},{y0:.3f}) {{{el}}};")
    for r in range(ROWS):
        for c in range(COLS):
            x, y = x0 + c * CELL, y0 - (r + 1) * CELL
            fill = "cHYB" if g[r, c] else "white"
            out.append(f"\\draw[black!30, line width=0.3pt, fill={fill}] ({x:.3f},{y:.3f}) rectangle ++({CELL},{CELL});")
    ty = y0 - (TARGET_ROW + 1) * CELL
    if rung == 0:
        xa, xb = x0 + 3 * CELL, x0 + 5 * CELL
        out.append(f"\\draw[black, line width=0.9pt] ({xa:.3f},{ty:.3f}) rectangle ({xb:.3f},{ty + CELL:.3f});")
    elif rung == 4:
        signs = (RUNG4_SIGNS["O3"] + RUNG4_SIGNS["OFN"]) if chem else "-" * (COLS // 2) + "+" * (COLS // 2)
        for c in range(COLS):
            sign = "$-$" if signs[c] == "-" else "$+$"
            colour = ", text=cDIR, font=\\tiny\\bfseries" if (chem and signs[c] == "+") else ""
            out.append(f"\\node[font=\\tiny, inner sep=0{colour}] at ({x0 + (c + 0.5) * CELL:.3f},{ty + CELL / 2:.3f}) {{{sign}}};")
        mid = x0 + COLS // 2 * CELL
        out.append(f"\\draw[black, line width=0.8pt] ({mid:.3f},{y0 + 0.05:.3f}) -- ({mid:.3f},{y0 - ROWS * CELL - 0.05:.3f});")
        top = y0 + (0.40 if chem else 0.04)
        out.append(f"\\node[font=\\tiny, anchor=south] at ({x0 + COLS * CELL / 4:.3f},{top:.3f}) {{O$_3$}};")
        out.append(f"\\node[font=\\tiny, anchor=south] at ({x0 + 3 * COLS * CELL / 4:.3f},{top:.3f}) {{OFN}};")
        if chem:
            for c in range(COLS):
                out.append(f"\\node[font=\\tiny, anchor=west, rotate=90, inner sep=1pt] at ({x0 + (c + 0.5) * CELL:.3f},{y0:.3f}) {{{RUNG4_A[c % 4]}}};")
            out.append(f"\\node[font=\\tiny, anchor=west, inner sep=1pt] at ({x0 + COLS * CELL + 0.08:.3f},{ty + CELL / 2:.3f}) {{Mn$\\to$Co}};")
    else:
        tx = x0 + TARGET_COL * CELL
        out.append(f"\\draw[black, line width=0.9pt] ({tx:.3f},{ty:.3f}) rectangle ++({CELL},{CELL});")
        out.append(f"\\node[font=\\tiny, inner sep=0] at ({tx + CELL / 2:.3f},{ty + CELL / 2:.3f}) {{?}};")
    if rung in (3, 4):
        out.append(f"\\draw[black, line width=0.9pt, densely dotted] ({x0 - 0.04:.3f},{ty:.3f}) rectangle ({x0 + COLS * CELL + 0.04:.3f},{ty + CELL:.3f});")
    return "\n".join(out)


HEAD = r"""\documentclass[border=4pt]{standalone}
\usepackage{tikz}
\usetikzlibrary{arrows.meta,calc,shadings}
\input{preamble}
\input{structure_icons}
\begin{document}\hyphenpenalty=10000\exhyphenpenalty=10000
\begin{tikzpicture}[font=\scriptsize]
"""


def v1(chem: bool = False) -> str:
    xs = [0.0, 3.55, 7.1, 10.65, 15.0]
    body = []
    for i, (title, what, job, state) in enumerate(RUNGS):
        x = xs[i]
        gx = x - COLS * CELL / 2
        body.append(f"\\node[font=\\scriptsize\\bfseries, text=cTEMPT] at ({x},2.75) {{{NAMES[i]}}};")
        body.append(f"\\node[font=\\scriptsize\\bfseries, align=center] at ({x},2.22) {{{title}}};")
        body.append(grid_tikz(i, gx, 1.30 if chem else 1.55, chem))
        dy = -0.13 if chem else 0.0
        body.append(f"\\node[align=center, text=black!80] at ({x},{-0.55 + dy}) {{{what}}};")
        body.append(f"\\node[align=center, font=\\scriptsize\\itshape] at ({x},{-1.2 + dy}) {{{job}}};")
        body.append(f"\\node[font=\\scriptsize\\itshape, text=black!65] at ({x},{-1.95 + dy / 2}) {{{state}}};")
    if chem:
        # the compound behind the grids: a cubic ABX3 perovskite
        body.append(r"\node[font=\scriptsize\bfseries] at (-3.15,2.75) {ABX$_3$ perovskite};")
        body.append(r"\node at (-3.15,1.05) {\perovskitecell{0.55}};")
        body.append(r"\node[align=left, anchor=north, font=\scriptsize, text=black!80] at (-3.15,-0.2) "
                    r"{{\color{atomA}\textbullet} A site: corners\\{\color{atomB}\textbullet} B site: centre\\"
                    r"{\color{atomO}\textbullet} anion X: faces};")
    # axis for rungs 0-3
    body.append(r"\shade[left color=cHYB, right color=cGOLD] (-1.4,-2.44) rectangle (11.9,-2.28);")
    body.append(r"\fill[cGOLD] (11.9,-2.52) -- (12.3,-2.36) -- (11.9,-2.20) -- cycle;")
    body.append(r"\node[font=\scriptsize] at (5.25,-2.68) {less computed data behind each prediction};")
    # branch to rung 4
    body.append(r"\draw[black!25, dashed] (12.85,3.0) -- (12.85,-2.5);")
    body.append(r"\draw[-{Stealth[length=2mm]}, black!70, line width=0.7pt] (11.95,0.9) to[out=10, in=170] (13.75,0.9);")
    body.append(r"\node[font=\scriptsize\itshape, align=center, text=black!75, fill=white, inner sep=1pt] at (12.85,0.35) {property\\depends on\\surroundings};")
    # legend
    body.append(r"\node[anchor=west, inner sep=0] (l0) at (-1.45,-3.2) {\tikz\draw[black!30, fill=cHYB] (0,0) rectangle (0.22,0.22);};")
    body.append(r"\node[anchor=west] (l1) at (l0.east) {computed};")
    body.append(r"\node[anchor=west, inner sep=0, xshift=8pt] (l2) at (l1.east) {\tikz\draw[black!30, fill=white] (0,0) rectangle (0.22,0.22);};")
    body.append(r"\node[anchor=west] (l3) at (l2.east) {not computed};")
    body.append(r"\node[anchor=west, inner sep=0, xshift=8pt] (l4) at (l3.east) {\tikz\draw[black, line width=0.9pt] (0,0) rectangle (0.22,0.22);};")
    body.append(r"\node[anchor=west] (l5) at (l4.east) {composition behind the prediction};")
    body.append(r"\node[anchor=west, inner sep=0, xshift=8pt] (l6) at (l5.east) {\tikz\draw[black, line width=0.9pt, densely dotted] (0,0) rectangle (0.5,0.22);};")
    body.append(r"\node[anchor=west] (l7) at (l6.east) {element never computed};")
    body.append(r"\node[anchor=west, text=black!65, xshift=8pt] at (l7.east) {rows: B-site elements, columns: A-site elements};")
    return HEAD + "\n".join(body) + "\n\\end{tikzpicture}\n\\end{document}\n"


def v2() -> str:
    xs = [0.0, 3.4, 6.8, 10.2]
    card = ("draw=black!25, rounded corners=2pt, fill=white, align=center, text width=2.95cm, "
            "inner sep=4pt, anchor=north")
    body = [r"\shade[left color=cHYB!75, right color=cHYB!6] (-1.3,-0.06) rectangle (11.6,0.06);",
            r"\fill[cHYB!6] (11.6,-0.2) -- (12.0,0) -- (11.6,0.2) -- cycle;",
            r"\node[font=\scriptsize, anchor=north] at (5.1,-0.42) {less computed data behind each prediction};"]
    for i, x in enumerate(xs):
        title, what, job, state = RUNGS[i]
        body.append(f"\\node[circle, fill=cHYB!{80 - 20 * i}, text={'white' if i < 2 else 'black'}, "
                    f"font=\\small\\bfseries, minimum size=0.62cm, inner sep=0] (m{i}) at ({x},0) {{{i}}};")
        body.append(f"\\node[{card}] (c{i}) at ({x},2.75) {{\\textbf{{{title}}}\\\\[3pt]{what}\\\\[3pt]"
                    f"\\emph{{{job}}}}};")
        body.append(f"\\draw[black!30] (m{i}) -- (c{i}.south);")
        body.append(f"\\node[font=\\scriptsize\\itshape, text=black!60, anchor=north] at ({x},-0.95) {{{state}}};")
    title, what, job, state = RUNGS[4]
    body.append(r"\node[circle, draw=cMAG, line width=0.9pt, fill=white, text=cMAG, font=\small\bfseries, "
                r"minimum size=0.62cm, inner sep=0] (m4) at (14.6,0) {4};")
    body.append(f"\\node[{card}, draw=cMAG!70, dashed] (c4) at (14.6,2.75) {{\\textbf{{{title}}}\\\\[3pt]{what}"
                f"\\\\[3pt]\\emph{{{job}}}}};")
    body.append(r"\draw[cMAG!60] (m4) -- (c4.south);")
    body.append(f"\\node[font=\\scriptsize\\itshape, text=black!60, anchor=north] at (14.6,-0.95) {{{state}}};")
    body.append(r"\draw[-{Stealth[length=2mm]}, cMAG, line width=0.8pt] (m3.south east) to[out=-35, in=-145] (m4.south west);")
    body.append(r"\node[font=\scriptsize\itshape, text=cMAG, align=center] at (12.4,-1.75) {branch: property depends\\on surroundings};")
    return HEAD + "\n".join(body) + "\n\\end{tikzpicture}\n\\end{document}\n"


if __name__ == "__main__":
    (HERE / "fig1_ladder.tex").write_text(v1(chem=True))
    print("wrote fig1_ladder.tex")
