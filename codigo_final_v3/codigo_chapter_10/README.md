# Chapter 10 — code annex

Scripts of the Toolboxes and Reference Laboratories of Chapter 10. Each script runs on its own with `python <script>.py` (Python 3; the figures need matplotlib and use the common style file `mcbook_style.py`). The terminal output of the runs used in the book is stored next to each script as `<script>.out`, and the figures in `figures/`.

| Section | Script | Running time |
|---|---|---|
| 10.3.6 Toolbox: Rate Sensitivity and Detailed Balance | `toolbox_rate_sensitivity.py` | about 1 second |
| 10.4.5 Toolbox: Testing a KMC Engine | `toolbox_kmc_engine.py` | about 2 seconds |
| 10.5.4 Reference Laboratory: Surface Diffusion from the Dilute Limit to a Crowded Lattice | `rl_10_5_diffusion_book.py` | about 15 seconds |
| 10.6.3 Reference Laboratory: Kinetic Transitions of the ZGB Model | `rl_10_1_zgb_book.py` | about 5 minutes |
| 10.6.6 Reference Laboratory: Adsorption, Desorption, and Diffusion with Lateral Interactions | `rl_10_2_ads_des_diff_book.py` | about 9 minutes |
| 10.6.7 Reference Laboratory: Ammonia Oxidation on Pt(533) | `rl_10_6_nh3_oxidation_book.py` | about 5 minutes |
| 10.7.4 Reference Laboratory: SOS Growth with Surface Diffusion | `rl_10_7_sos_growth_book.py` | about 8 minutes |
| 10.8.3 Toolbox: NEB and Dimer on a Model Surface | `toolbox_neb_dimer.py` | about 17 seconds |

The Toolboxes are `toolbox_rate_sensitivity.py` (Section 10.3.6), `toolbox_kmc_engine.py` (Section 10.4.5; it also draws Figure 10.3), and `toolbox_neb_dimer.py` (Section 10.8.3). The Reference Laboratories are run with `python rl_10_5_diffusion_book.py` (Section 10.5.4), `python rl_10_1_zgb_book.py` (Section 10.6.3; same rules as `run_zgb_bkl` in the repository script `s5_zgb_catalysis.py`), `python rl_10_2_ads_des_diff_book.py` (Section 10.6.6; engine `dynamic_catalog.py`; `check_s4.py` compares the corrected repository script `s4_ads_des_diff_kmc.py` with its original version `s4_ads_des_diff_kmc_original.py`), `python rl_10_6_nh3_oxidation_book.py` (Section 10.6.7; it uses `nh3_pt533_model.py`, the network and parameters of Rafti et al. 2012 with its rate equations, and `nh3_kmc.py`, the well-mixed and lattice KMC), and `python rl_10_7_sos_growth_book.py` (Section 10.7.4; engine `sos_kmc.py`). Each book script accepts the argument `plot` to redraw its figure from the CSV files, which hold the data of the book runs; the `.out` files hold their terminal output. All averages over configurations weight each visited state by its residence time.
