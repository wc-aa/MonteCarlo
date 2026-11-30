# Chapter 8 — code annex

Scripts of the Toolboxes and Reference Laboratories of Chapter 8. Each script runs on its own with `python <script>.py` (Python 3; the figures need matplotlib and use the common style file `mcbook_style.py`). The terminal output of the runs used in the book is stored next to each script as `<script>.out`, and the figures in `figures/`.

| Section | Script | Running time |
|---|---|---|
| 8.1.4 Toolbox: Widom Insertion in a Dilute and a Dense Hard-Sphere Fluid | `toolbox_widom_hard_spheres.py` | about 30 seconds |
| 8.3.7 Toolbox: Testing a GEMC Engine on the Ideal Gas | `toolbox_gemc_ideal_gas_test.py` | about 15 seconds |
| 8.4.5 Reference Laboratory: Liquid–Vapor Coexistence of the Lennard-Jones Fluid | `rl_8_1_gemc_lj_book.py` | about 35 minutes per temperature in pure Python |
| 8.6.3 Toolbox: Single-Histogram Reweighting and Its Overlap Limit | `toolbox_reweighting_overlap.py` | about 2 seconds |

The three Toolboxes use the routines of `gemc_toolbox.py`. The Reference Laboratory of Section 8.4.5 is run with `python rl_8_1_gemc_lj_book.py run T` for T = 0.85, 1.00, and 1.10 (about 35 minutes each in pure Python; it uses `gemc_lj_monocomponente.py`), and then with `python rl_8_1_gemc_lj_book.py` for the table `rl_8_1_gemc_lj.csv` and the figure. The files `rl_8_1_samples_T*.csv` and `rl_8_1_gemc_lj_book_run_T*.out` are the samples and terminal logs of the book runs.
