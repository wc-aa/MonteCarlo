# Chapter 6 — code annex

Scripts of the Toolboxes and Reference Laboratories of Chapter 6. Each script runs on its own with `python <script>.py` (Python 3; the figures need matplotlib and use the common style file `mcbook_style.py`). The terminal output of the runs used in the book is stored next to each script as `<script>.out`, and the figures in `figures/`.

| Section | Script | Running time |
|---|---|---|
| 6.7.2 Reference Laboratory: Bulk Soft-RPM Electrolyte with Incremental Ewald Summation | `s1_ewald_incremental.py` | about one minute |
| 6.7.4 Reference Laboratory: Charged Slab with the Yeh–Berkowitz Correction | `s2_yeh_berkowitz_slab_correction.py` | about one minute |
| 6.7.6 Reference Laboratory: Wolf Shifted Potential versus Ewald | `s3_wolf_vs_ewald.py` | about 18 minutes with Numba, which is optional but strongly recommended |

All three Reference Laboratories require NumPy, SciPy, and matplotlib; `s3_wolf_vs_ewald.py` runs much faster with Numba. The numbers of Sections 6.7.2 and 6.7.4 were obtained with `rl_6_1_6_2_numbers.py` (results in `rl_6_numbers.json`), and Figure 6.19 and the numbers of Section 6.7.6 with `rl_6_3_wolf_vs_ewald_book.py` (results in `rl_6_3_numbers.json`). The `.out` files are the terminal logs of those runs.
