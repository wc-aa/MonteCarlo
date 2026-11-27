# Chapter 13 — code annex

Scripts of the Toolboxes and Reference Laboratories of Chapter 13. Each script runs on its own with `python <script>.py` (Python 3; the figures need matplotlib and use the common style file `mcbook_style.py`). The terminal output of the runs used in the book is stored next to each script as `<script>.out`, and the figures in `figures/`.

| Section | Script | Running time |
|---|---|---|
| 13.1.5 Toolbox: Same Equilibrium, Different Mixing | `toolbox_double_well_mixing.py` | about 3 seconds |
| 13.2.7 Toolbox: Jarzynski in a Displaced Harmonic Trap | `toolbox_jarzynski_trap.py` | about 5 seconds |
| 13.2.8 Toolbox: Crooks and BAR for a Change of Stiffness | `toolbox_crooks_bar.py` | about 6 seconds |
| 13.3.9 Toolbox: An Instantaneous Proposal against an NCMC Protocol | `toolbox_ncmc_trap.py` | about 4 seconds |
| 13.3.10 Toolbox: Gradual Insertion into a Dense Fluid | `toolbox_gcncmc_insertion.py` | about 5 seconds |
| 13.4.8 Toolbox: Hybrid Monte Carlo in a Double Well | `toolbox_hmc_double_well.py` | about 3 seconds |
| 13.4.9 Toolbox: A Symplectic and a Nonsymplectic Integrator | `toolbox_verlet_euler.py` | about 1 second |
| 13.5.9 Toolbox: BAR against the Exponential Average | `toolbox_bar_exp.py` | about 3 seconds |
| 13.5.10 Toolbox: An Alchemical Exchange with a Known Answer | `toolbox_ncmc_alchemical.py` | about 6 seconds |
| 13.6.8 Toolbox: Umbrella Sampling with and without Overlap | `toolbox_umbrella_wham.py` | about 1 second |
| 13.7.4 Toolbox: A Current That Does Not Decay | `toolbox_ness_particle.py` | about 27 seconds |
| 13.7.7 Toolbox: Relaxation after a Quench | `toolbox_quench_ising.py` | about 5 seconds |
| 13.8.5 Toolbox: A Common Validation Harness | `toolbox_validation_harness.py` | about 8 seconds |

`toolbox_validation_harness.py` (Section 13.8.5) imports the other Toolboxes and runs a reduced version of each against an exact or independent reference; it draws no figure.
