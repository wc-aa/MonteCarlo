# Chapter 12 — code annex

Scripts of the Toolboxes and Reference Laboratories of Chapter 12. Each script runs on its own with `python <script>.py` (Python 3; the figures need matplotlib and use the common style file `mcbook_style.py`). The terminal output of the runs used in the book is stored next to each script as `<script>.out`, and the figures in `figures/`.

| Section | Script | Running time |
|---|---|---|
| 12.1.5 Toolbox: Building and Auditing a Profile | `toolbox_density_profile.py` | about 1 second |
| 12.2.3 Toolbox: Auditing a Continuous Wall | `toolbox_steele_wall.py` | about 1 second |
| 12.2.6 Toolbox: Pressure, Fugacity, and Activity | `toolbox_pressure_fugacity.py` | about 1 second |
| 12.3.6 Toolbox: Langmuir Statistics as a Validation Test | `toolbox_langmuir_gcmc.py` | about 8 seconds |
| 12.4.6 Toolbox: Invariances and Derivatives | `toolbox_excess_fluctuations.py` | about 1 second |
| 12.5.5 Toolbox: A Mixture That Can Be Enumerated | `toolbox_three_state_mixture.py` | about 5 seconds |
| 12.5.8 Reference Laboratory: The BET Isotherm as the Exact Result of a Column Model | `rl_12_1_bet_book.py` | about 7 minutes |
| 12.6.9 Toolbox: Reconstruction versus Exact Enumeration | `toolbox_tmmc_exact.py` | about 12 seconds |
| 12.7.2 Reference Laboratory: Coexisting Coverages of the Two-Dimensional Lattice Gas | `rl_12_2_lattice_gas_coexistence_book.py` | about 23 minutes |
| 12.7.7 Toolbox: An Exact Landscape and a Macroscopic Limit | `toolbox_landscape_kelvin.py` | about 2 seconds |
| 12.8.10 Toolbox: How Much the Samples Are Really Worth | `toolbox_block_errors.py` | about 1 second |

The Reference Laboratories are run with `python rl_12_1_bet_book.py` (Section 12.5.8; it calls the corrected repository script `s7_bet_multilayer.py`; the original is `s7_bet_multilayer_original.py`) and `python rl_12_2_lattice_gas_coexistence_book.py` (Section 12.7.2; corrected repository script `s8_2d_phase_transition.py`, original `s8_2d_phase_transition_original.py`; `fs_check.py` and `above_tc_check.py` are the size check and the check above T_c, with their logs). Each book script accepts the argument `plot` to redraw its figure from the CSV file.
