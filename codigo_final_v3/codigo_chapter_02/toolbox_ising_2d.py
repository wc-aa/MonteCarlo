#!/usr/bin/env python3
"""
Toolbox (Section 2.2.7): Metropolis Monte Carlo simulation of the 2D Ising model.
Computes the mean energy per spin <E>/N and the mean absolute magnetization |<M>|
on an L x L square lattice with periodic boundary conditions.
"""

import math
import random


def simulate_ising_2d(L=16, T=2.0, n_sweeps=1000, seed=42, record=False):
    random.seed(seed)
    N = L * L
    J = 1.0
    beta = 1.0 / T

    # Start from the ordered ferromagnetic state (+1)
    spin = [[1 for _ in range(L)] for _ in range(L)]

    # Precomputed Metropolis factors: delta_E can only take the values {-8, -4, 0, 4, 8}
    exp_table = {dE: math.exp(-beta * dE) for dE in [-8, -4, 0, 4, 8]}

    # Equilibration (100 sweeps)
    for _ in range(100):
        for _ in range(N):
            i = random.randint(0, L - 1)
            j = random.randint(0, L - 1)
            s = spin[i][j]
            # Periodic neighbors
            nb = (spin[(i + 1) % L][j] + spin[(i - 1) % L][j] +
                  spin[i][(j + 1) % L] + spin[i][(j - 1) % L])
            dE = 2 * J * s * nb
            if dE <= 0 or random.random() < exp_table[dE]:
                spin[i][j] = -s

    # Production
    sum_E = 0.0
    sum_abs_M = 0.0
    series = []                      # |M|/N after each sweep, recorded only for the figure

    for sweep in range(n_sweeps):
        for _ in range(N):
            i = random.randint(0, L - 1)
            j = random.randint(0, L - 1)
            s = spin[i][j]
            nb = (spin[(i + 1) % L][j] + spin[(i - 1) % L][j] +
                  spin[i][(j + 1) % L] + spin[i][(j - 1) % L])
            dE = 2 * J * s * nb
            if dE <= 0 or random.random() < exp_table[dE]:
                spin[i][j] = -s

        # Measurement after each sweep
        E_total = 0.0
        M_total = 0.0
        for i in range(L):
            for j in range(L):
                s = spin[i][j]
                M_total += s
                # Count only the right and down bonds to avoid double counting
                E_total -= J * s * (spin[(i + 1) % L][j] + spin[i][(j + 1) % L])

        sum_E += E_total / N
        sum_abs_M += abs(M_total) / N
        if record:
            series.append(abs(M_total) / N)

    out = {
        "L": L,
        "T": T,
        "E_per_spin": sum_E / n_sweeps,
        "M_abs_per_spin": sum_abs_M / n_sweeps,
    }
    if record:
        out["series"] = series
        out["spins"] = [row[:] for row in spin]
    return out


def main():
    # T = 1.8 < T_c (Onsager T_c = 2.269 J/k_B): ferromagnetic phase, |M| ~ 1
    res_low_T = simulate_ising_2d(L=10, T=1.8, n_sweeps=500, record=True)
    print(f"Ising 2D (T = 1.8 < T_c): <E>/N = {res_low_T['E_per_spin']:.4f} | |<M>| = {res_low_T['M_abs_per_spin']:.4f}")
    assert res_low_T["M_abs_per_spin"] > 0.85, "Ferromagnetic order expected at low temperature"

    # T = 3.0 > T_c: disordered paramagnetic phase, |M| ~ 0
    res_high_T = simulate_ising_2d(L=10, T=3.0, n_sweeps=500, record=True)
    print(f"Ising 2D (T = 3.0 > T_c): <E>/N = {res_high_T['E_per_spin']:.4f} | |<M>| = {res_high_T['M_abs_per_spin']:.4f}")
    assert res_high_T["M_abs_per_spin"] < 0.45, "Magnetic disorder expected at high temperature"
    print("2D Ising test passed.")
    plot_runs(res_low_T, res_high_T)


def plot_runs(lo, hi):
    """(a), (b) final configurations of the two runs; (c) |M|/N after each production sweep."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    import mcbook_style as st
    st.apply()
    fig = plt.figure(figsize=(10.5, 3.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 2.1])
    cmap = ListedColormap(["#FFFFFF", st.BLUE])
    for k, (res, lab) in enumerate([(lo, "(a)"), (hi, "(b)")]):
        ax = fig.add_subplot(gs[0, k])
        ax.imshow(res["spins"], cmap=cmap, vmin=-1, vmax=1)
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(True); sp.set_color("#999999")
        ax.set_title(f"{lab} $T = {res['T']}$")
    ax = fig.add_subplot(gs[0, 2])
    ax.plot(lo["series"], color=st.BLUE, lw=1.2, label=f"$T = {lo['T']}$")
    ax.plot(hi["series"], color=st.VERMILION, lw=1.2, label=f"$T = {hi['T']}$")
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("production sweep")
    ax.set_ylabel(r"$|M|/N$")
    ax.set_title("(c) magnetization per spin")
    ax.legend(loc="center right", fontsize=10)
    fig.tight_layout()
    print(f"  final configurations: |M|/N = {abs(sum(map(sum, lo['spins']))) / 100:.2f} (T = {lo['T']}), "
          f"{abs(sum(map(sum, hi['spins']))) / 100:.2f} (T = {hi['T']}); std of |M|/N over the sweeps: "
          f"{_std(lo['series']):.3f} and {_std(hi['series']):.3f}")
    st.save(fig, "toolbox_ising_2d")


def _std(v):
    m = sum(v) / len(v)
    return math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1))


if __name__ == "__main__":
    main()
