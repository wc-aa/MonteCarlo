# Chapter 11 — code annex

Scripts of the Toolboxes and Reference Laboratories of Chapter 11. Each script runs on its own with `python <script>.py` (Python 3; the figures need matplotlib and use the common style file `mcbook_style.py`). The terminal output of the runs used in the book is stored next to each script as `<script>.out`, and the figures in `figures/`.

| Section | Script | Running time |
|---|---|---|
| 11.1.6 Toolbox: Isomerization in Two State Spaces | `toolbox_isomerization.py` | about 2 seconds |
| 11.2.9 Toolbox: The Reactive Weight Step by Step | `toolbox_reactive_weight.py` | about 3 seconds |
| 11.3.8 Toolbox: Exact Dimerization | `toolbox_dimerization.py` | about 2 seconds |
| 11.3.9 Reference Laboratory: Ammonia Synthesis with Null Particles | `rl_11_1_haber_null_particles_book.py` | about 70 seconds |
| 11.4.5 Toolbox: Bias and Reweighting on a Discrete Path | `toolbox_expanded_ensemble.py` | about 3 seconds |
| 11.4.6 Reference Laboratory: Direct Moves and a Fractional Path | `rl_11_4_rx_cfc_book.py` | about 16 minutes on two processor cores |
| 11.4.9 Reference Laboratory: Reactive Gibbs Ensemble of an Isomerizing Fluid | `rl_11_4_reactive_gibbs_book.py` | about 5 minutes |
| 11.4.11 Reference Laboratory: Ammonia Synthesis at High Pressure | `rl_11_4_haber_rxnpt_book.py` | about 10 minutes |
| 11.5.7 Toolbox: A Small Enumerable Network | `toolbox_reversible_graphs.py` | about 12 seconds |
| 11.7.2 Toolbox: High Acceptance, Few Independent Samples | `toolbox_acceptance_ess.py` | about 2 seconds |

The Toolboxes are `toolbox_isomerization.py` (Section 11.1.6), `toolbox_reactive_weight.py` (Section 11.2.9), `toolbox_dimerization.py` (Section 11.3.8), `toolbox_expanded_ensemble.py` (Section 11.4.5), `toolbox_reversible_graphs.py` (Section 11.5.7), and `toolbox_acceptance_ess.py` (Section 11.7.2). The Reference Laboratories are run with `python rl_11_1_haber_null_particles_book.py` (Section 11.3.9; it runs the corrected repository script `s2_ammonia_synthesis.py` and its original version `s2_ammonia_synthesis_original.py`), `python rl_11_4_rx_cfc_book.py` (Section 11.4.6; engine `rx_cfc.py`), `python rl_11_4_reactive_gibbs_book.py` (Section 11.4.9; engine `rx_gibbs.py`), and `python rl_11_4_haber_rxnpt_book.py` (Section 11.4.11; engine `haber_rxnpt.py`). Each book script accepts the argument `plot` to redraw its figure from the CSV files, which hold the data of the book runs; the `.out` files hold their terminal output. The Toolbox scripts perform the Metropolis test in logarithms with ln(1 − u), 0 ≤ u < 1, so that the logarithm never receives zero.
