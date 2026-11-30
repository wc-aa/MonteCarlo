# Chapter 3 — code annex

Scripts of the Toolboxes and Reference Laboratories of Chapter 3. Each script runs on its own with `python <script>.py` (Python 3; the figures need matplotlib and use the common style file `mcbook_style.py`). The terminal output of the runs used in the book is stored next to each script as `<script>.out`, and the figures in `figures/`.

| Section | Script | Running time |
|---|---|---|
| 3.1.4 Toolbox: Ideal Gas in NPT and $\mu VT$ | `toolbox_ideal_gas_ensembles.py` | about one second |
| 3.1.5 Toolbox: Widom Test Particles | `toolbox_widom_ideal_gas.py` | about one second |
| 3.2.6 Toolbox: Hard-Sphere Simulation in NVT | `toolbox_hard_spheres_nvt.py` | a few seconds |
| 3.3.4 Toolbox: GCMC Simulation of Hard Spheres | `toolbox_gcmc_hard_spheres.py` | less than a second |
| 3.3.5 Reference Laboratory: Hard Spheres at the Carnahan–Starling Activity | `s8_esferas_duras_muvt_carnahan_starling.py` | about 8 minutes |
| 3.4.5 Toolbox: 2D Lattice-Gas Simulation | `toolbox_lattice_gas_2d.py` | about 25 seconds |
| 3.5.2 Reference Laboratory: The 1D Ising Chain versus the Transfer Matrix | `s11_ising_1d.py` | about 5 minutes |
| 3.5.5 Toolbox: Ising Simulation and Analytical Benchmarks | `toolbox_ising_1d_2d.py` | a few seconds |

Reference Laboratories: `s8_esferas_duras_muvt_carnahan_starling.py` (corrected single-trial insertion) and `s11_ising_1d.py` are the laboratory scripts; the figures and numbers of the book were produced with the drivers `rl_3_1_hard_spheres_gcmc_book.py` and `rl_3_2_ising_1d_book.py` (fixed seeds; figure style in `bookstyle.py`). They require NumPy and matplotlib. `toolbox_widom_ideal_gas.py` imports `toolbox_hard_spheres_nvt.py`, so both must be in the same folder.
