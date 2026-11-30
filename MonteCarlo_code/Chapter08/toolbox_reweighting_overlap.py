"""Toolbox (Chapter 8): single-histogram reweighting and its overlap limit.

N independent three-dimensional harmonic oscillators, U = sum_i |r_i|^2 / 2, are sampled by Metropolis
Monte Carlo at beta_0 = 1. The energies are then reweighted to other temperatures with Equation (8.56),
using reweighted_mean of gemc_toolbox.py, and compared with the exact equipartition result
<U> = 3N / (2 beta). The effective number of samples, (sum w)^2 / sum w^2, measures the overlap.
"""
import math
import numpy as np
import matplotlib.pyplot as plt
import mcbook_style as S
from gemc_toolbox import reweighted_mean

N, BETA0 = 50, 1.0
SWEEPS_EQ, SWEEPS = 500, 20000
rng = np.random.default_rng(7)

x = rng.normal(0, 1, (N, 3))
u = 0.5 * np.sum(x * x, axis=1)
energies = []
for sweep in range(SWEEPS_EQ + SWEEPS):
    trial = x + rng.uniform(-1.5, 1.5, (N, 3))       # one trial per oscillator; they are independent
    u_new = 0.5 * np.sum(trial * trial, axis=1)
    acc = np.log(rng.random(N)) < -BETA0 * (u_new - u)
    x[acc], u[acc] = trial[acc], u_new[acc]
    if sweep >= SWEEPS_EQ:
        energies.append(float(u.sum()))
energies = np.array(energies)


def n_eff(beta):
    lw = -(beta - BETA0) * energies
    w = np.exp(lw - lw.max())
    return w.sum() ** 2 / np.sum(w * w)


print(f"N = {N} oscillators, {SWEEPS} samples at beta_0 = {BETA0}; <U> = {energies.mean():.2f} (exact {1.5 * N / BETA0:.2f})")
print(" beta    exact <U>   reweighted <U>   rel. error   N_eff")
betas = np.linspace(0.5, 2.0, 61)
rw = np.array([reweighted_mean(list(energies), list(energies), BETA0, b) for b in betas])
for b in (0.5, 0.7, 0.9, 1.1, 1.3, 1.6, 2.0):
    m = reweighted_mean(list(energies), list(energies), BETA0, b)
    ex = 1.5 * N / b
    print(f" {b:.2f}   {ex:9.2f}   {m:13.2f}   {100 * (m - ex) / ex:+8.1f} %   {n_eff(b):8.1f}")

S.apply()
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.3))
bb = np.linspace(0.5, 2.0, 200)
ax1.plot(bb, 1.5 * N / bb, color=S.BLACK, ls='--', lw=1.6, label=r'exact, $3N/2\beta$')
ax1.plot(betas, rw, 'o', color=S.BLUE, ms=5, label=r'reweighted from $\beta_0 = 1$')
ax1.axvline(BETA0, color=S.GREY, lw=1)
ax1.set_xlabel(r'$\beta$'); ax1.set_ylabel(r'$\langle U \rangle$'); ax1.set_title('(a) Reweighted mean energy'); ax1.legend()
ax2.semilogy(betas, [n_eff(b) for b in betas], color=S.VERMILION)
ax2.axhline(100, color=S.GREY, ls=':', lw=1.4)
ax2.axvline(BETA0, color=S.GREY, lw=1)
ax2.set_xlabel(r'$\beta$'); ax2.set_ylabel(r'effective samples $N_{\mathrm{eff}}$'); ax2.set_title('(b) Overlap with the sampled state')
fig.tight_layout()
S.save(fig, 'toolbox_reweighting_overlap')
