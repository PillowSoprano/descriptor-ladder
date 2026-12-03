# Checks added for the PRX Intelligence version

Run every command from the repository root with the environment of the main README.
Each script takes its inputs as arguments and writes only where it is told to.

| file | what it gives | command |
|---|---|---|
| `maxwell_scan.py` | Redundant compositions and minimum-norm error against theta for m = 14, 26, 52 (main-text Fig. 6). About 25 minutes. | `python prxi_checks/maxwell_scan.py data/interim/castelli_raw.parquet out.csv` |
| `fig7_scan.csv` | Output of the line above; its medians are `figures/fig7_n*.dat`. | |
| `psi_dat.py` | Limiting density [Psi_7]_+ (`figures/fig7_psi.dat`). | `python prxi_checks/psi_dat.py out.dat 7` |
| `mp_corank.py` | Rank and redundant relations of the Materials Project's 1,366 perovskites (65 for the pair model). | `python prxi_checks/mp_corank.py reports/mp_perovskite_compositions.csv` |
| `degree_law.py` | Additive estimate behind "about 420 random compositions" (Section S10). | `python prxi_checks/degree_law.py .` |
| `replay_only.py` | Table S39 replay for chosen test sets. Uses single-threaded BLAS so ties break the same way every run; 15-22 minutes and about 3 GB per test set, so run one at a time. | `OMP_NUM_THREADS=1 python prxi_checks/replay_only.py . out.csv 0 1 2` |
| `replay_reach.py` | The compositions needed to reach the database's error, from a replay CSV. | `python prxi_checks/replay_reach.py prxi_checks/mp_replay_10testsets.csv` |
| `mp_replay_10testsets.csv`, `mp_replay_reach_*.csv` | Ten-test-set replay and its reach numbers (Table S39, `reports/experiments/si_tables/tab_mp_replay_prxi.tex`). | |
| `gap_class.py` | Never-computed pairs per candidate composition for the 15,858 open candidates and the rule's first 200, with a random-200 baseline (Section S16). | `python prxi_checks/gap_class.py .` |
| `shape_condition_c7.py` | Exact check of the shape condition at c = 7: the 21 Bernstein differences and a Sturm count (Section S19.7). Needs sympy; seconds. | `python prxi_checks/shape_condition_c7.py 7` |
| `c7_numbers.py` | theta_peel(7), theta_Max(7), Psi_7 at the peeling point and the stability margin (Section S19). Needs mpmath; a few minutes. | `python prxi_checks/c7_numbers.py` |
| `figure_preflight.py` | Font sizes of figure PDFs at a given printed width, and the hue families they use. Needs pymupdf. | `python prxi_checks/figure_preflight.py --width-mm 178 figures/*.pdf` |
