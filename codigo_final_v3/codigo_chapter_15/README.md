# Chapter 15 — code annex

Scripts of the Toolboxes and Reference Laboratories of Chapter 15. Each script runs on its own with `python <script>.py` (Python 3; the figures need matplotlib and use the common style file `mcbook_style.py`). The terminal output of the runs used in the book is stored next to each script as `<script>.out`, and the figures in `figures/`.

| Section | Script | Running time |
|---|---|---|
| 15.1.6 Toolbox: Thermodynamic Converter and Convention Auditor | `toolbox_reservoir_conventions.py` | about 1 second |
| 15.2.7 Toolbox: GCMC in a Porous Framework with BlockPockets and the Absolute–Excess Conversion | `toolbox_raspa_porous_gcmc.py` | about 63 seconds |
| 15.3.5 Toolbox: Numerical Verification of the Intrafragment Cancellation in CBMC | `toolbox_fragment_cbmc.py` | about 6 seconds |
| 15.4.5 Toolbox: A Gibbs-Ensemble Engine with a Towhee-Style Cumulative Selector | `toolbox_gibbs_ensemble.py` | about 3 seconds |
| 15.5.5 Toolbox: Coupled–Decoupled CBMC and a GPU/CPU Cost Model | `toolbox_coupled_decoupled_cbmc.py` | about 6 seconds |
| 15.6.3 Toolbox: The Bias of Omitting full_energy and an Expanded Ensemble with Frozen Weights | `toolbox_md_mc_boundary.py` | about 7 seconds |
| 15.7.5 Toolbox: Frozen-Configuration Energy Auditor and Correlated-Series Analyzer | `toolbox_frozen_energy_audit.py` | about 1 second |
| 15.8.4 Toolbox: A Multi-Engine Translator and a Cross-Cutting Validation Harness | `toolbox_translator_harness.py` | about 5 seconds |

`toolbox_raspa_porous_gcmc.py` imports the Peng–Robinson functions of `toolbox_reservoir_conventions.py`, and `toolbox_translator_harness.py` (Section 15.8.4) imports the other Toolboxes and draws no figure.
