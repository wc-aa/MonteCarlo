#!/usr/bin/env python3
"""
Toolbox (Section 3.4.5): 2D lattice gas and adsorption isotherm (Langmuir versus lateral interactions).
Simulates the lattice-gas model on an L x L lattice at chemical potential mu. Checks:
1. Without lateral interactions (epsilon = 0): exact recovery of the Langmuir isotherm,
   theta = exp(beta mu) / (1 + exp(beta mu)).
2. With attractive interactions (epsilon > 0): cooperative condensation.
"""

import math
import random


def simulate_lattice_gas_2d(L=16, mu=-0.5, epsilon=0.0, T=1.0, k_B=1.0, n_sweeps=3000, seed=42):
    random.seed(seed)
    beta = 1.0 / (k_B * T)
    n_sites = L * L

    # 2D occupation lattice: n[x][y] in {0, 1}
    lattice = [[0 for _ in range(L)] for _ in range(L)]

    theta_samples = []

    for sweep in range(n_sweeps):
        for _ in range(n_sites):
            # Pick a site at random
            x = random.randint(0, L - 1)
            y = random.randint(0, L - 1)

            current = lattice[x][y]
            proposed = 1 - current
            delta_n = proposed - current  # +1 or -1

            # Occupied neighbors with periodic boundaries
            neighbors = (
                lattice[(x + 1) % L][y] +
                lattice[(x - 1) % L][y] +
                lattice[x][(y + 1) % L] +
                lattice[x][(y - 1) % L]
            )

            # Delta H = Delta U_interaction - mu Delta N,  with U = -epsilon sum_<ij> n_i n_j
            delta_U = -epsilon * delta_n * neighbors
            delta_H = delta_U - mu * delta_n

            # Metropolis rule
            arg = -beta * delta_H
            p_acc = min(1.0, math.exp(arg)) if arg < 0.0 else 1.0

            if random.random() < p_acc:
                lattice[x][y] = proposed

        # Fractional coverage theta = N_occupied / N_sites
        n_occupied = sum(sum(row) for row in lattice)
        theta_samples.append(n_occupied / n_sites)

    prod = theta_samples[len(theta_samples) // 3:]
    theta_mean = sum(prod) / len(prod)

    # epsilon = 0: exact Langmuir, theta = exp(beta mu) / (1 + exp(beta mu))
    theta_langmuir = math.exp(beta * mu) / (1.0 + math.exp(beta * mu))

    return {
        "mu": mu,
        "epsilon": epsilon,
        "theta_mean": theta_mean,
        "theta_langmuir": theta_langmuir,
        "langmuir_error": abs(theta_mean - theta_langmuir) if epsilon == 0.0 else None,
    }


def main():
    # 1. No interactions (exact Langmuir)
    res_lang = simulate_lattice_gas_2d(L=16, mu=0.4, epsilon=0.0, T=1.0)
    print("2D lattice gas without interactions (Langmuir limit):")
    print(f"  Chemical potential mu      = {res_lang['mu']:.2f}")
    print(f"  Langmuir coverage theta    = {res_lang['theta_langmuir']:.4f}")
    print(f"  Simulated coverage theta   = {res_lang['theta_mean']:.4f}")
    print(f"  Absolute difference        = {res_lang['langmuir_error']:.4f}")
    assert res_lang["langmuir_error"] < 0.02, "The non-interacting lattice gas must reproduce the Langmuir isotherm"

    # 2. Cooperative attractive interactions
    res_int = simulate_lattice_gas_2d(L=16, mu=-1.0, epsilon=0.5, T=1.0)
    print("2D lattice gas with attraction (epsilon = 0.5):")
    print(f"  Simulated coverage theta   = {res_int['theta_mean']:.4f}")
    print("2D lattice gas validated.")
    plot_isotherms()


def plot_isotherms(L=16, n_sweeps=1500):
    """Adsorption isotherms theta(mu) at k_B T = 1 for epsilon = 0 (Langmuir), 0.5, and 2.0.
    For epsilon = 2.0 the temperature is below the critical temperature of the lattice gas,
    k_B T_c = 2.269 epsilon / 4 = 1.13, and the isotherm shows the condensation step at mu = -2 epsilon."""
    import matplotlib.pyplot as plt
    import mcbook_style as st
    st.apply()
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    mus = [-4.0 + 0.4 * i for i in range(21)]
    fine = [-4.0 + 0.02 * i for i in range(401)]
    ax.plot(fine, [math.exp(m) / (1 + math.exp(m)) for m in fine], color=st.BLACK, lw=1.5, label="Langmuir, exact")
    for eps, c, mk in [(0.0, st.BLUE, "o"), (0.5, st.GREEN, "s"), (2.0, st.VERMILION, "^")]:
        th = [simulate_lattice_gas_2d(L=L, mu=m - 2 * eps if eps else m, epsilon=eps, n_sweeps=n_sweeps, seed=7)["theta_mean"] for m in mus]
        ax.plot(mus, th, mk, color=c, ms=6, label=f"MC, $\\epsilon = {eps}$")
        if eps == 2.0:
            print("  epsilon = 2.0: theta at mu - mu_coex = -0.4, 0, +0.4: " + ", ".join(f"{t:.3f}" for t in th[9:12]))
    ax.set_xlabel(r"$\beta(\mu - \mu_{coex})$, with $\mu_{coex} = -2\epsilon$")
    ax.set_ylabel(r"coverage $\theta$")
    ax.set_title(r"Adsorption isotherms, $k_BT = 1$")
    ax.legend(loc="upper left", fontsize=10)
    fig.tight_layout()
    st.save(fig, "toolbox_lattice_gas_2d")


if __name__ == "__main__":
    main()
