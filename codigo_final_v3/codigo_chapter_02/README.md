# Chapter 2 — code annex

Scripts of the Toolboxes and Reference Laboratories of Chapter 2. Each script runs on its own with `python <script>.py` (Python 3; the figures need matplotlib and use the common style file `mcbook_style.py`). The terminal output of the runs used in the book is stored next to each script as `<script>.out`, and the figures in `figures/`.

| Section | Script | Running time |
|---|---|---|
| 2.1.4 Toolbox: 1D Metropolis Sampling in a Bistable Potential | `toolbox_metropolis_1d.py` | about one second |
| 2.2.4 Reference Laboratory: 2D Ising Model versus the Exact Solution | `s1_ising_2d_metropolis_vs_onsager.py` | about one minute |
| 2.2.6 Reference Laboratory: The Lennard-Jones Liquid and Its $g(r)$ | `s2_lennard_jones_nvt_rdf.py` | about one minute |
| 2.2.7 Toolbox: Simulation of the 2D Ising Model | `toolbox_ising_2d.py` | about one second |
| 2.3.5 Toolbox: Evaluation of the NPT Volume Move | `toolbox_npt_volume_move.py` | less than a second |
| 2.4.5 Toolbox: GCMC Simulation of an Ideal Gas | `toolbox_gcmc_ideal_gas.py` | about one second |
| 2.5.3 Toolbox: Semi-Grand Canonical Simulation of an Ideal Binary Mixture | `toolbox_semigrand_binary.py` | less than a second |

Reference Laboratories: `s1_ising_2d_metropolis_vs_onsager.py` and `s2_lennard_jones_nvt_rdf.py` are the laboratory scripts; the figures and numbers of the book were produced with the drivers `rl_2_1_ising_2d_onsager_book.py` and `rl_2_2_lennard_jones_nvt_rdf_book.py` (fixed seeds, data in the `.csv` files; their figure style is in `bookstyle.py`). They require NumPy and matplotlib.
