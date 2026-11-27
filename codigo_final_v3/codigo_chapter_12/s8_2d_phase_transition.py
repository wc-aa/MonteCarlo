"""
Monolayer condensation and 2D phase transitions with Metropolis Monte Carlo for a lattice gas
This script models a 2D lattice gas with attractive nearest-neighbor interactions.
It shows a first-order phase transition below the critical temperature,
signaled by hysteresis in the density and by fluctuation peaks (susceptibility).

CORREGIDO (v6):
- The run was not reproducible (unseeded global generator); it now has a seed.
- The "sanity check" required hysteresis. With 59 sweeps per point, the loop width
  depends on the protocol (steps per point, size, initialization) and is not an
  equilibrium property (Section 12.7.4), so that check rewarded the lack of
  equilibration. It was replaced by a comparison with exact results for the model: at
  mu = -2J (particle-hole symmetry) the coverages of the two coexisting phases are
  (1 -/+ M0)/2, with M0 = [1 - sinh(beta J/2)^-4]^(1/8) the Onsager-Yang spontaneous
  magnetization of the equivalent Ising model (J_I = J/4).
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

def run_lattice_gas_gcmc(mu_eff, J, beta, L=16, n_steps=20000, initial_lattice=None, seed=None):
    """
    Runs a GCMC simulation of an interacting 2D lattice gas.
    """
    rng = np.random.default_rng(seed)   # CORREGIDO (v6): explicit seed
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
        site = rng.integers(0, M)
        # Sum of the neighbor states
        n_sum = sum(lattice[nbr] for nbr in neighbors[site])

        if lattice[site] == 0:
            # Insertion: 0 -> 1
            # Delta U = -J * n_sum - mu_eff
            delta_U = -J * n_sum - mu_eff
            if rng.random() < np.exp(-beta * delta_U):
                lattice[site] = 1
                N += 1
        else:
            # Removal: 1 -> 0
            # Delta U = J * n_sum + mu_eff
            delta_U = J * n_sum + mu_eff
            if rng.random() < np.exp(-beta * delta_U):
                lattice[site] = 0
                N -= 1

    # Production
    theta_list = []
    N_list = []

    for step in range(n_steps):
        site = rng.integers(0, M)
        n_sum = sum(lattice[nbr] for nbr in neighbors[site])

        if lattice[site] == 0:
            delta_U = -J * n_sum - mu_eff
            if rng.random() < np.exp(-beta * delta_U):
                lattice[site] = 1
                N += 1
        else:
            delta_U = J * n_sum + mu_eff
            if rng.random() < np.exp(-beta * delta_U):
                lattice[site] = 0
                N -= 1

        if step % 5 == 0:
            theta_list.append(N / M)
            N_list.append(N)

    avg_theta = np.mean(theta_list)
    var_N = np.var(N_list)
    susceptibility = beta * var_N / M

    return avg_theta, susceptibility, lattice

def onsager_yang_coverages(J, beta):
    """CORREGIDO (v6): exact coverages of the dilute and dense phases at mu = -2J (square lattice).
    Lattice gas with nearest-neighbor attraction J <-> Ising with J_I = J/4; Onsager-Yang M0."""
    k = np.sinh(2.0 * beta * J / 4.0) ** -4
    if k >= 1.0:
        return 0.5, 0.5          # T >= Tc: a single phase
    m0 = (1.0 - k) ** 0.125
    return 0.5 * (1.0 - m0), 0.5 * (1.0 + m0)


def coexistence_check(J=1.0, beta=2.5, L=32, sweeps=2000, seed=7):
    """CORREGIDO (v6): at mu = -2J, starting from the empty and from the full lattice, each run
    stays in its phase and its mean coverage must match the Onsager-Yang value."""
    M = L * L
    lo, hi = onsager_yang_coverages(J, beta)
    th_lo, _, _ = run_lattice_gas_gcmc(-2.0 * J, J, beta, L, sweeps * M, np.zeros(M, dtype=int), seed=seed)
    th_hi, _, _ = run_lattice_gas_gcmc(-2.0 * J, J, beta, L, sweeps * M, np.ones(M, dtype=int), seed=seed + 1)
    return (th_lo, lo), (th_hi, hi)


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
    for k, mu in enumerate(mu_values):
        theta, sus, lattice = run_lattice_gas_gcmc(mu, J, beta, L, n_steps, initial_lattice=lattice, seed=k)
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
    for k, mu in enumerate(reversed(mu_values)):
        theta, sus, lattice = run_lattice_gas_gcmc(mu, J, beta, L, n_steps, initial_lattice=lattice, seed=100 + k)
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

    # Hysteresis-loop area (reported only)
    diff_area = np.sum(np.abs(np.array(adsorption_theta) - np.array(desorption_theta)))
    print(f"Hysteresis area index: {diff_area:.4f}")
    # CORREGIDO (v6): the loop width depends on the protocol; it is not used as a check.
    (t_lo, e_lo), (t_hi, e_hi) = coexistence_check(J, beta)
    print(f"Coexistence at mu = -2J, T = {1/beta:.2f}: dilute phase {t_lo:.4f} (exact {e_lo:.4f}), "
          f"dense phase {t_hi:.4f} (exact {e_hi:.4f})")
    assert abs(t_lo - e_lo) < 0.01 and abs(t_hi - e_hi) < 0.01, "coexistence coverages far from Onsager-Yang"
    print("Check passed.")

if __name__ == "__main__":
    main()
