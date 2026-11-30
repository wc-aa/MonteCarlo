# Chapter 7 — Monte Carlo Simulations Applied to the Study of Polymers
## Code of the Toolboxes and Reference Laboratories

These scripts produce every figure and number quoted in the Toolbox and Reference Laboratory
subsections of Chapter 7 (version v7). The code is not reproduced in the chapter; it belongs to
the code annex of the book and to the `chapter_07` folder of the companion repository.

Requirements: Python 3.9 or later, NumPy, SciPy, Matplotlib. Each script is self-contained
except for `common_plot.py` (plot style and file saving), which must be in the same folder.
Figures are written to `figures/` as PNG and SVG. Every script fixes its random seed (2026), so
a run reproduces the numbers of the book exactly.

| Section | Script | What it checks | Running time |
|---|---|---|---|
| 7.2.3 Toolbox: Ideal Chains | `toolbox_ideal_chains.py` | ⟨R²⟩ = (N−1)b², ⟨Rg²⟩ = (N²−1)b²/6N, Gaussian P(R) | seconds |
| 7.2.5 Toolbox: RIS Chain | `toolbox_ris_chain.py` | C_n against the exact finite-n value and Flory's C∞ | seconds |
| 7.3.4 Toolbox: Chain Observables | `toolbox_chain_observables.py` | gyration-tensor ratios, exact FJC structure factor, Kratky plot | ~30 s |
| 7.4.2 Toolbox: Simple Sampling vs Rosenbluth | `toolbox_rosenbluth_growth.py` | exact enumeration (n ≤ 12), ⟨W⟩ = c_n, weight degeneracy | ~30 s |
| 7.4.4 Toolbox: Local Metropolis Moves | `toolbox_local_moves.py` | bond conservation, ideal limit, τ_int(N) | ~4 min |
| 7.5.2 Reference Laboratory: Pivot vs Reptation | `rl_pivot_vs_reptation.py` | exact ⟨R²⟩, τ_int of both algorithms, ν = 3/4 in 2D | ~2 min |
| 7.5.4 Toolbox: CBMC Growth | `toolbox_cbmc_growth.py` | μ_ex independent of k, variance against k | ~2 min |
| 7.6.1 Reference Laboratory: Real Chain in Good Solvent | `rl_real_chain_good_solvent.py` | ν against 0.5877 (with correction to scaling), ⟨Rg²⟩/⟨R²⟩ against 0.1599, S(q), C(s) | ~10 min |

Usage: `python <script>.py`. The terminal output of the runs used in the book is stored next to
each script as `<script>.out`.

Origin of the code: the scripts were written for v7 from the listings of the v6 chapter
(Listings 7.1–7.12 and the pseudocode of the former Appendix 7.A), which they replace.
