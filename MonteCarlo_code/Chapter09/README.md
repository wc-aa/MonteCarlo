# Chapter 9 — code annex

Scripts of the Toolboxes and Reference Laboratories of Chapter 9. Each script runs on its own with `python <script>.py` (Python 3; the figures need matplotlib and use the common style file `mcbook_style.py`). The terminal output of the runs used in the book is stored next to each script as `<script>.out`, and the figures in `figures/`.

| Section | Script | Running time |
|---|---|---|
| 9.1.4 Toolbox: Ideal and Coupled Titration Sites | `toolbox_titration_sites.py` | about 1 second |
| 9.2.6 Toolbox: Testing Weights, Proposals, and Reversibility | `toolbox_cphmc_acceptance.py` | about 1 second |
| 9.3.3 Reference Laboratory: Titration of a Weak Polyacid in Implicit Solvent | `s3_polielectrolito_cphmc.py` | about 10 seconds |
| 9.3.5 Toolbox: Switching Stages in an NCMC Proposal | `toolbox_ncmc_switching.py` | about 3 seconds |
| 9.4.6 Reference Laboratory: The Donnan Potential and Charge Regulation from Explicit Ion Exchanges | `rl_9_2_donnan_book.py` | about 15 seconds |
| 9.5.3 Reference Laboratory: Swelling of a Weak Polyacid Gel and Ion Partitioning in an Ionizable Pore | `rl_9_3_gel_pore_book.py` | about 8 minutes |
| 9.5.6 Toolbox: Joint Distribution of a Chemical and a Structural Variable | `toolbox_joint_distribution.py` | about 1 second |

The Toolboxes are `toolbox_titration_sites.py` (Section 9.1.4), `toolbox_cphmc_acceptance.py` (Section 9.2.6), `toolbox_ncmc_switching.py` (Section 9.3.5), and `toolbox_joint_distribution.py` (Section 9.5.6); each runs a self test before printing. `donnan_mean_field.py` holds the ideal Donnan and charge-regulation solutions of Sections 9.4.2–9.4.4 and draws Figure 9.8. The Reference Laboratories are run with `python rl_9_1_polyelectrolyte_book.py` (Section 9.3.3; it uses the author's script `s3_polielectrolito_cphmc.py`), `python rl_9_2_donnan_book.py` (Section 9.4.6; it uses `s8_donnan_iones_explicitos.py`, `s4_donnan_equilibrio.py`, `donnan_regulation_mc.py`, and `donnan_mean_field.py`), and `python rl_9_3_gel_pore_book.py` (Section 9.5.3, about 8 minutes; it uses `gel_pore_mc.py`; `python rl_9_3_gel_pore_book.py plot` redraws the figure from the CSV files). The CSV files are the data of the book runs and the `.out` files their terminal output.
