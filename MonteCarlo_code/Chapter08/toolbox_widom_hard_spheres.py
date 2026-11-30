"""Toolbox (Chapter 8): Widom insertion in a dilute and a dense hard-sphere fluid.

A canonical Monte Carlo simulation of N hard spheres (diameter sigma = 1) is run at two packing
fractions. In every sweep a set of ghost particles is inserted at random positions; for hard spheres
the Boltzmann factor of Equation (8.8) is 1 if the ghost overlaps no sphere and 0 otherwise, so that
beta*mu_ex = -ln(P_insertion). The estimates are compared with the Carnahan-Starling equation of state.
"""
import math
import numpy as np
import matplotlib.pyplot as plt
import mcbook_style as S

N_CELLS = 3                     # fcc lattice of 4*3^3 = 108 spheres
N = 4 * N_CELLS ** 3
SWEEPS_EQ, SWEEPS = 300, 2000
GHOSTS = 2000                   # ghost insertions per sweep
rng = np.random.default_rng(2026)


def carnahan_starling_mu(eta):
    """beta*mu_ex = beta*A_ex/N + Z - 1 from the Carnahan-Starling equation of state."""
    a_ex = (4 * eta - 3 * eta ** 2) / (1 - eta) ** 2
    z = (1 + eta + eta ** 2 - eta ** 3) / (1 - eta) ** 3
    return a_ex + z - 1


def fcc(rho):
    a = (4 / rho) ** (1 / 3)
    base = np.array([[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]])
    cells = np.array([[i, j, k] for i in range(N_CELLS) for j in range(N_CELLS) for k in range(N_CELLS)])
    return ((cells[:, None, :] + base[None]).reshape(-1, 3) + 0.25) * a, a * N_CELLS


def overlaps(pos, trial, box, skip=None):
    d = pos - trial
    d -= box * np.round(d / box)
    r2 = np.einsum('ij,ij->i', d, d)
    if skip is not None:
        r2[skip] = np.inf
    return np.any(r2 < 1.0)


def run(eta):
    rho = 6 * eta / math.pi
    pos, box = fcc(rho)
    delta, accepted, counts = 0.1, 0, []
    for sweep in range(SWEEPS_EQ + SWEEPS):
        acc_sweep = 0
        for _ in range(N):
            i = rng.integers(N)
            trial = (pos[i] + rng.uniform(-delta, delta, 3)) % box
            if not overlaps(pos, trial, box, skip=i):
                pos[i] = trial
                acc_sweep += 1
        if sweep < SWEEPS_EQ:                       # tuning only during preparation
            delta *= 1.05 if acc_sweep / N > 0.4 else 0.95
            continue
        accepted += acc_sweep
        ghosts = rng.uniform(0, box, (GHOSTS, 3))
        d = ghosts[:, None, :] - pos[None, :, :]
        d -= box * np.round(d / box)
        free = np.all(np.einsum('gij,gij->gi', d, d) >= 1.0, axis=1)
        counts.append(int(free.sum()))
    counts = np.array(counts)
    return counts, accepted / (N * SWEEPS), delta


def block_mu(counts, n_blocks=20):
    """beta*mu_ex = -ln P_insert of the whole run, with the error of P from blocks (delta method).
    Averaging -ln p over blocks is biased upward (Jensen) when a block has few successful insertions."""
    blocks = counts[: len(counts) // n_blocks * n_blocks].reshape(n_blocks, -1)
    p = blocks.sum(1) / (blocks.shape[1] * GHOSTS)
    p_all = counts.sum() / (len(counts) * GHOSTS)
    return -math.log(p_all), (p.std(ddof=1) / math.sqrt(n_blocks)) / p_all


S.apply()
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.3))
print(f"N = {N} hard spheres, {SWEEPS} production sweeps, {GHOSTS} ghosts per sweep")
print(" eta    rho*   P_insert     beta*mu_ex (Widom)   Carnahan-Starling")
for eta, color in ((0.05, S.BLUE), (0.35, S.VERMILION)):
    counts, acc, delta = run(eta)
    p = counts.sum() / (len(counts) * GHOSTS)
    mu, err = block_mu(counts)
    cs = carnahan_starling_mu(eta)
    print(f" {eta:.2f}  {6 * eta / math.pi:.3f}  {p:.3e}   {mu:7.3f} +/- {err:.4f}      {cs:7.3f}")
    n_ins = np.arange(1, len(counts) + 1) * GHOSTS
    running = -np.log(np.maximum(np.cumsum(counts), 0.5) / n_ins)
    ax1.plot(n_ins, running, color=color, label=fr'$\eta = {eta}$')
    ax1.axhline(cs, color=color, ls='--', lw=1.5)
    if eta == 0.35:
        k = np.arange(counts.max() + 1)
        ax2.bar(k, np.bincount(counts) / len(counts), color=color, alpha=0.85, label='simulation')
        lam = counts.mean()
        ax2.plot(k, np.exp(-lam) * lam ** k / np.array([math.factorial(int(x)) for x in k]), 'o--',
                 color=S.BLACK, lw=1.2, ms=5, label='Poisson, same mean')
ax1.set_xscale('log'); ax1.set_xlabel('number of ghost insertions'); ax1.set_ylabel(r'running $\beta\mu_{\mathrm{ex}}$')
ax1.set_title('(a) Running Widom estimate'); ax1.legend(loc='center right')
ax2.set_xlabel(f'successful insertions per sweep (of {GHOSTS})'); ax2.set_ylabel('fraction of sweeps')
ax2.set_title(r'(b) Dense fluid, $\eta = 0.35$'); ax2.legend()
ax2.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
fig.tight_layout()
S.save(fig, 'toolbox_widom_hard_spheres')
