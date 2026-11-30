# Chapter 14 — code annex

Scripts of the Toolboxes and Reference Laboratories of Chapter 14. Each script runs on its own with `python <script>.py` (Python 3; the figures need matplotlib and use the common style file `mcbook_style.py`). The terminal output of the runs used in the book is stored next to each script as `<script>.out`, and the figures in `figures/`.

| Section | Script | Running time |
|---|---|---|
| 14.1.6 Toolbox: Classical Thermal Contraction versus Quantum Zero-Point Delocalization | `toolbox_zero_point.py` | about 14 seconds |
| 14.2.6 Toolbox: The Harmonic Oscillator as an Exact Test of VMC | `toolbox_vmc_harmonic.py` | about 3 seconds |
| 14.2.7 Toolbox: A Slater–Jastrow Helium Atom | `toolbox_vmc_helium.py` | about 19 seconds |
| 14.3.6 Toolbox: Bare DMC in a Harmonic Trap | `toolbox_dmc_bare.py` | about 11 seconds |
| 14.3.7 Toolbox: Guided DMC for the Hydrogen Atom | `toolbox_dmc_guided.py` | about 17 seconds |
| 14.4.4 Toolbox: Staging versus Local Sampling of a Ring Polymer | `toolbox_pimc_staging.py` | about 5 seconds |
| 14.4.5 Reference Laboratory: Bead, Centroid, and Energy Estimators of the Ring Polymer | `rl_14_1_pimc_estimators_book.py` | about 90 seconds |
| 14.4.7 Toolbox: Two Bosons and a Permutation Move | `toolbox_pimc_bosons.py` | about 3 seconds |
| 14.5.5 Toolbox: Guided Fixed-Node DMC for Two Fermions | `toolbox_fixed_node.py` | about 6 seconds |
| 14.5.6 Toolbox: Green's-Function Estimators and the Sign Ratio in AFQMC | `toolbox_afqmc_sign.py` | about 27 seconds |
| 14.6.5 Toolbox: VMC Training of a Neural Ansatz in Pure NumPy | `toolbox_nqs_vmc.py` | about 7 seconds |
| 14.7.5 Toolbox: A Cross-Cutting Validation Harness | `toolbox_validation_harness.py` | about 20 seconds |

The Reference Laboratory of Section 14.4.5 is run with `python rl_14_1_pimc_estimators_book.py` (about 90 seconds; it calls the corrected repository script `s4_pimc_staging.py`, and the original is `s4_pimc_staging_original.py`); `python rl_14_1_pimc_estimators_book.py --plot` redraws its figure from `rl_14_1_pimc_estimators.csv`, and its terminal output is `rl_14_1_pimc_estimators_book.out`. `toolbox_validation_harness.py` (Section 14.7.5) imports the other Toolboxes and draws no figure.
