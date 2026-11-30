"""
Monolayer condensation and 2D phase transitions with Metropolis Monte Carlo for a lattice gas
This script models a 2D lattice gas with attractive nearest-neighbor interactions.
It shows a first-order phase transition below the critical temperature,
signaled by hysteresis in the density and by fluctuation peaks (susceptibility).
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def get_neighbors(site, L):
    """
    Returns the 4 nearest neighbors on an L x L 2D lattice with periodic boundary conditions.
    """
    row = site // L
    col = site % L

    up = ((row - 1) % L) * L + col
    down = ((row + 1) % L) * L + col
    left = row * L + ((col - 1) % L)
    right = row * L + ((col + 1) % L)

    return [up, down, left, right]

def run_lattice_gas_gcmc(mu_eff, J, beta, L=16, n_steps=20000, initial_lattice=None):
    """
    Runs a GCMC simulation of an interacting 2D lattice gas.
    """
    M = L * L
    if initial_lattice is None:
        lattice = np.zeros(M, dtype=int)
    else:
        lattice = initial_lattice.copy()

    N = np.sum(lattice)

    # Store the neighbor lists for speed
    neighbors = [get_neighbors(i, L) for i in range(M)]

    # Equilibration
    n_eq = n_steps // 5
    for step in range(n_eq):
        site = np.random.randint(0, M)
        # Sum of the neighbor states
        n_sum = sum(lattice[nbr] for nbr in neighbors[site])

        if lattice[site] == 0:
            # Insertion: 0 -> 1
            # Delta U = -J * n_sum - mu_eff
            delta_U = -J * n_sum - mu_eff
            if np.random.rand() < np.exp(-beta * delta_U):
                lattice[site] = 1
                N += 1
        else:
            # Removal: 1 -> 0
            # Delta U = J * n_sum + mu_eff
            delta_U = J * n_sum + mu_eff
            if np.random.rand() < np.exp(-beta * delta_U):
                lattice[site] = 0
                N -= 1

    # Production
    theta_list = []
    N_list = []

    for step in range(n_steps):
        site = np.random.randint(0, M)
        n_sum = sum(lattice[nbr] for nbr in neighbors[site])

        if lattice[site] == 0:
            delta_U = -J * n_sum - mu_eff
            if np.random.rand() < np.exp(-beta * delta_U):
                lattice[site] = 1
                N += 1
        else:
            delta_U = J * n_sum + mu_eff
            if np.random.rand() < np.exp(-beta * delta_U):
                lattice[site] = 0
                N -= 1

        if step % 5 == 0:
            theta_list.append(N / M)
            N_list.append(N)

    avg_theta = np.mean(theta_list)
    var_N = np.var(N_list)
    susceptibility = beta * var_N / M

    return avg_theta, susceptibility, lattice

def main():
    print("=== Phase transition of a 2D lattice gas with GCMC ===")

    # Parameters
    L = 16             # 16x16 lattice
    J = 1.0            # Attractive nearest-neighbor interaction
    beta = 2.5         # Inverse temperature (T = 0.4 < Tc = 0.567)
    n_steps = 15000    # Steps per point

    # Range of chemical potentials (centered at -2.0, which is -z*J/2 for z=4 neighbors)
    mu_values = np.linspace(-3.2, -0.8, 15)

    # Adsorption sweep (increasing mu)
    adsorption_theta = []
    adsorption_sus = []
    lattice = np.zeros(L*L, dtype=int)

    print("\nAdsorption sweep:")
    print(f"{'mu_eff':>8} | {'theta':>10} | {'susceptibility':>15}")
    print("-" * 40)
    for mu in mu_values:
        theta, sus, lattice = run_lattice_gas_gcmc(mu, J, beta, L, n_steps, initial_lattice=lattice)
        adsorption_theta.append(theta)
        adsorption_sus.append(sus)
        print(f"{mu:8.3f} | {theta:10.4f} | {sus:15.4f}")

    # Desorption sweep (decreasing mu)
    desorption_theta = []
    desorption_sus = []
    # Start the desorption from the last adsorption configuration
    print("\nDesorption sweep:")
    print(f"{'mu_eff':>8} | {'theta':>10} | {'susceptibility':>15}")
    print("-" * 40)
    for mu in reversed(mu_values):
        theta, sus, lattice = run_lattice_gas_gcmc(mu, J, beta, L, n_steps, initial_lattice=lattice)
        desorption_theta.append(theta)
        desorption_sus.append(sus)
        print(f"{mu:8.3f} | {theta:10.4f} | {sus:15.4f}")

    desorption_theta.reverse()
    desorption_sus.reverse()

    # Save results and plot
    plt.figure(figsize=(12, 5))

    # Density plot (hysteresis)
    plt.subplot(1, 2, 1)
    plt.plot(mu_values, adsorption_theta, 'r-o', label='Adsorption')
    plt.plot(mu_values, desorption_theta, 'b-s', label='Desorption')
    plt.xlabel(r'Effective chemical potential $\mu_{\mathrm{eff}}$')
    plt.ylabel(r'Coverage $\theta$')
    plt.title('2D monolayer condensation: hysteresis loop')
    plt.grid(True)
    plt.legend()

    # Susceptibility plot
    plt.subplot(1, 2, 2)
    plt.plot(mu_values, adsorption_sus, 'r-o', label='Adsorption')
    plt.plot(mu_values, desorption_sus, 'b-s', label='Desorption')
    plt.xlabel(r'Effective chemical potential $\mu_{\mathrm{eff}}$')
    plt.ylabel(r'Fluctuation susceptibility $\chi$')
    plt.title('Fluctuations peak at the phase boundary')
    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    import os
    os.makedirs("../figuras", exist_ok=True)
    fig_path = "../figuras/fig_s4_2d_phase.png"
    plt.savefig(fig_path, dpi=300)
    print(f"\nFigure saved to: {fig_path}")

    # Sanity check: area of the hysteresis loop
    diff_area = np.sum(np.abs(np.array(adsorption_theta) - np.array(desorption_theta)))
    print(f"Hysteresis area index: {diff_area:.4f}")
    assert diff_area > 0.05, "The lattice-gas simulation did not show the expected phase-transition hysteresis."
    print("Check passed.")

if __name__ == "__main__":
    main()
