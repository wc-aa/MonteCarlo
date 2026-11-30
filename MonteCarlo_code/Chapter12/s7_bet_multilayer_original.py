#!/usr/bin/env python3
"""
BET-type multilayer adsorption (Brunauer-Emmett-Teller, 1938): an extension of
the Langmuir lattice gas to a stack of layers per site (0, 1, 2, ... layers),
where the first layer binds to the surface with energy eps_1 (strong) and the
upper layers bind to each other with the liquid condensation energy eps_L
(weaker), as BET theory postulates.

GCMC move: at each grid site we try to add or remove ONE layer at the top of
the local stack ("staircase" model: each column can only grow/shrink from its
top).

Sanity check: the simulated isotherm N(p/p0) (mean number of layers) must fit
the analytic BET equation reasonably well -in functional FORM, not only at one
point-:

    N(x) = C x / [(1-x) (1 - x + C x)],   x = p/p0

by comparing the relative root-mean-square error between the simulated isotherm
and the best BET fit over the same range of x.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit


def bet_isotherm(x, C):
    return C * x / ((1 - x) * (1 - x + C * x))


def run_bet_gcmc(x, eps1, epsL, beta, L=12, n_steps=40000, max_layers=40):
    """x = p/p0 (reduced activity). The chemical potential relative to the bulk
    liquid is mu - mu_liq = kT ln(x); the TOP layer of a column is always the one
    inserted/removed."""
    M = L * L
    heights = np.zeros(M, dtype=int)
    n_equil = n_steps // 5
    n_sum, n_count = 0.0, 0

    for step in range(n_steps):
        site = np.random.randint(M)
        h = heights[site]
        eps_add = eps1 if h == 0 else epsL   # energy of layer h+1 when it is added
        # insert or remove with equal attempt probability
        if np.random.random() < 0.5:
            if h < max_layers:
                d_u = eps_add - np.log(x) / beta
                if np.random.random() < min(1.0, np.exp(-beta * d_u)):
                    heights[site] = h + 1
        else:
            if h > 0:
                eps_remove = eps1 if h == 1 else epsL
                d_u = np.log(x) / beta - eps_remove
                if np.random.random() < min(1.0, np.exp(-beta * d_u)):
                    heights[site] = h - 1

        if step >= n_equil:
            n_sum += heights.mean()
            n_count += 1

    return n_sum / n_count


if __name__ == '__main__':
    print("=" * 60)
    print("  BET-type multilayer adsorption")
    print("=" * 60)

    beta = 1.0
    eps1, epsL = -2.0, 0.0    # C = exp(-beta*(eps1-epsL)) ~ exp(2); epsL=0 = bulk-liquid reference (standard BET)

    x_values = np.array([0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4])
    n_values = np.array([run_bet_gcmc(x, eps1, epsL, beta) for x in x_values])

    print("  x=p/p0   N (mean layers, simulated)")
    for x, n in zip(x_values, n_values):
        print(f"  {x:5.2f}    {n:.3f}")

    popt, _ = curve_fit(bet_isotherm, x_values, n_values, p0=[10.0], maxfev=5000)
    C_fit = popt[0]
    n_bet_fit = bet_isotherm(x_values, C_fit)

    rel_err = np.sqrt(np.mean(((n_values - n_bet_fit) / np.maximum(n_bet_fit, 1e-3)) ** 2))
    print(f"\n  BET fit: C = {C_fit:.2f}")
    print(f"  RMS relative error between simulation and BET fit: {100*rel_err:.1f}%")

    ok_fit = rel_err < 0.25
    ok_shape = n_values[-1] > n_values[0] * 3   # strong BET-type growth as p0 is approached
    print(f"\n  Sanity check (1) the simulated isotherm fits BET reasonably well "
          f"(err<25%) -> {'PASS' if ok_fit else 'FAIL'}")
    print(f"  Sanity check (2) N grows strongly as p/p0 -> 1 "
          f"(multilayer) -> {'PASS' if ok_shape else 'FAIL'}")
    assert ok_fit, "the simulated isotherm should fit the BET form reasonably well"
    assert ok_shape, "N should grow sharply near saturation (multilayer)"

    x_fine = np.linspace(0.02, 0.75, 100)
    fig, ax = plt.subplots(figsize=(6.5, 5))
    ax.plot(x_values, n_values, 'o', color='#1565C0', label='GCMC (simulated)', markersize=7)
    ax.plot(x_fine, bet_isotherm(x_fine, C_fit), '-', color='#B71C1C',
            label=f'BET fit (C={C_fit:.1f})')
    ax.set_xlabel('x = p/p0')
    ax.set_ylabel('N (mean adsorbed layers)')
    ax.set_title('BET-type multilayer adsorption isotherm')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    import os
    os.makedirs("../figuras", exist_ok=True)
    fig_path = "../figuras/fig_s12_bet_isotherm.png"
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)
    print(f"\n  Figure saved: {fig_path}")
