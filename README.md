# Descriptor ladder: code and data

This repository regenerates every table and figure of the manuscript "Observation Structure Governs Data Selection, Domain Priors, and Rigidity Thresholds in Combinatorial Learning"
(PRX Intelligence submission) and its Supplemental Material.

## Layout

- `src/prfield/`: designs, descriptors, models and metrics.
- `scripts/`: one or more scripts per Supplemental Material table; the file map in the last
  section of the Supplemental Material names the script behind each table.
- `prxi_checks/`: the scripts and outputs added for the PRX Intelligence version: the redundancy
  scan and limiting density of main-text Figure 6, the ten-test-set replay of Table S39, the gap
  classification of Section S16, and the exact checks of Section S19. See `prxi_checks/README.md`.
- `figures/`: the TikZ/pgfplots source and data of main-text Figures 1 to 7.
- `data/interim/`: the Castelli perovskite grid as used.
- `data/raw/emery_wolverton/`: the Emery-Wolverton ABO3 table, unchanged, with its source and licence.
- `data/raw/mp_perovskites/`: the ABX3 perovskite entries of the Materials Project, unchanged, with
  their database version, source and licence.
- `data/raw/mp_perovskites/mp_formation_energies.csv`: the formation energies of those entries, from
  the same database version.
- `reports/`: every output file behind the tables, so results can be checked without rerunning.
  The selection, replay, elpasolite, network, ion-unit and element-vector analyses write to
  `reports/experiments/`, together with the LaTeX tables (`si_tables/`) and figure data
  (`figures/`) generated from them.
  Intermediate curve files larger than 25 MB are left out; the commands of the table that uses
  them regenerate them first.

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python scripts/download_data.py
.venv/bin/python scripts/download_experiment_inputs.py
```

`download_data.py` fetches the GB1 double-mutant scores and the raw Castelli files from their public
sources. The derived Castelli tables in `data/interim/` are included, so the materials analyses run
without the download. `download_experiment_inputs.py` fetches the elpasolite set from qmml.org, the
per-composition Matbench results at a fixed commit of the Matbench repository and the element vectors
of ElementEmbeddings 0.8.0, and checks each archive against its SHA-256. The elpasolite archive is a
Python 2 pickle; the script reads it with an unpickler that accepts only numpy arrays.

The site-token networks (`scripts/nn_tokens.py`, Tables S46 to S48) additionally need `jax` and
`optax`, which `requirements.txt` does not pin.

## Reproducing a table

```bash
.venv/bin/python reproduce.py --list      # every table and the commands behind it
.venv/bin/python reproduce.py S4          # one table
.venv/bin/python reproduce.py --all       # every table
```

Runs that take longer than a few minutes are marked in `--list`.

The greedy selection rules pick the composition with the largest variance reduction at each step.
The design-only rule meets near-ties among these scores, which different BLAS libraries break
differently, so its errors in Tables S34 to S40 can differ slightly between machines; on the
replay of Table S39 the descriptor-aware rule, random selection and the Materials Project order
reproduce exactly.

## Data sources

- Castelli et al., Energy Environ. Sci. 5, 9034 (2012); figshare doi:10.6084/m9.figshare.7215323 (MIT).
- Emery and Wolverton, Sci. Data 4, 170153 (2017); figshare doi:10.6084/m9.figshare.5334142 (CC BY 4.0).
- Horton et al., Nat. Mater. 24, 1522 (2025); Materials Project, database version 2026.09.28 (CC BY 4.0).
- Olson et al., Curr. Biol. 24, 2643 (2014); GB1 double-mutant scan.
- Faber et al., Phys. Rev. Lett. 117, 135502 (2016); elpasolite set ABC2D6-16, qmml.org.
- Dunn et al., npj Comput. Mater. 6, 138 (2020); Matbench v0.1 results, github.com/materialsproject/matbench.
- Onwuli et al. (2023), doi:10.1039/D3DD00121K; ElementEmbeddings 0.8.0 (MIT).
- Elemental properties from pymatgen.

## Licence

The code and the outputs in `reports/` are released under the MIT licence in `LICENSE`. The
Castelli table in `data/interim/` is derived from records released under the MIT licence, and the
Emery-Wolverton table and the Materials Project entries keep their CC BY 4.0 licence, as does the
composition list `reports/mp_perovskite_compositions.csv` derived from the latter; a `SOURCE.md`
beside each data folder states its source.

## Main-text figures

Each figure compiles on its own with `pdflatex` from inside `figures/` (TeX Live with pgfplots).
Figure 2 includes `fig1_ladder.pdf`, so compile `fig1_ladder.tex` first.

| main-text figure | source | data |
|---|---|---|
| 1 | `fig1_master.tex` | `fig1b_curves.dat` |
| 2 | `fig2_states_regimes.tex`, `fig1_ladder.tex` (written by `make_fig1_ladder.py`) | inline |
| 3 | `fig3_design.tex` | `fig3_castelli_*.dat`, `fig3_emery_*.dat`; panel e: `fig3_disc_*.dat` (medians from `reports/experiments/ew_discovery_summary.csv`) |
| 4 | `fig1_uses.tex` | `fig1_uses.dat`, `fig1_example.dat`, `fig2_anova.dat` |
| 5 | `fig2_coverage_prxi.tex` | `fig2cov_*.dat` |
| 6 | `fig7_maxwell.tex` | `fig7_n*.dat` (medians of `prxi_checks/fig7_scan.csv`), `fig7_psi.dat` (`prxi_checks/psi_dat.py`) |
| 7 | `fig4_neural.tex` | `fig4_rung*.dat` |

