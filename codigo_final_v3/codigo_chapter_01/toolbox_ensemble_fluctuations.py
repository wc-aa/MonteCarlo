#!/usr/bin/env python3
"""
Toolbox (Section 1.5.7): Canonical fluctuations and the macroscopic limit.
Evaluates the mean energy <E>, the heat capacity C_V, and shows the suppression
of relative fluctuations sigma_E / <E> ~ 1 / sqrt(N) for a monatomic ideal gas.
"""

import math


def analyze_system_fluctuations(N_particles, T=300.0):
    k_B = 1.380649e-23  # J / K
    # Monatomic ideal gas:
    # <E> = (3/2) N k_B T,  C_V = (3/2) N k_B
    # sigma_E^2 = k_B T^2 C_V = (3/2) N (k_B T)^2
    # Relative fluctuation: sigma_E / <E> = sqrt(2 / (3 N))

    E_mean = 1.5 * N_particles * k_B * T
    C_V = 1.5 * N_particles * k_B
    sigma_E = math.sqrt(k_B * (T**2) * C_V)
    relative_fluctuation = sigma_E / E_mean

    return {
        "N": N_particles,
        "E_mean_J": E_mean,
        "C_V_J_K": C_V,
        "sigma_E_J": sigma_E,
        "relative_fluctuation": relative_fluctuation,
    }


def main():
    print(f"{'N particles':<15} | {'<E> (J)':<15} | {'sigma_E (J)':<15} | {'sigma_E / <E>':<15}")
    print("-" * 65)
    for N in [10, 100, 10000, 10**6, 10**12, int(6.022e23)]:
        res = analyze_system_fluctuations(N)
        print(f"{N:<15.2e} | {res['E_mean_J']:<15.4e} | {res['sigma_E_J']:<15.4e} | {res['relative_fluctuation']:<15.4e}")

    res_macro = analyze_system_fluctuations(int(6.022e23))
    assert res_macro["relative_fluctuation"] < 1e-11, "Macroscopic fluctuations must be negligible"
    print("\nSuppression of thermodynamic fluctuations in the limit N -> infinity shown.")
    plot_fluctuations()


def sampled_relative_fluctuation(N, n_samples=20000, seed=7):
    """Draws the energy of N ideal-gas atoms from the canonical distribution, E/(k_B T) ~ Gamma(3N/2),
    and returns the relative standard deviation of the sample."""
    import random
    rng = random.Random(seed)
    E = [rng.gammavariate(1.5 * N, 1.0) for _ in range(n_samples)]
    m = sum(E) / n_samples
    sd = math.sqrt(sum((e - m) ** 2 for e in E) / (n_samples - 1))
    return sd / m


def plot_fluctuations():
    import matplotlib.pyplot as plt
    import mcbook_style as st
    st.apply()
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    Ns = [10 ** (k / 4) for k in range(0, 101)]
    ax.loglog(Ns, [analyze_system_fluctuations(N)["relative_fluctuation"] for N in Ns],
              color=st.BLUE, label=r"exact: $\sigma_E/\langle E\rangle = \sqrt{2/(3N)}$")
    Ns_s = [10, 30, 100, 300, 1000, 3000, 10000]
    rel = [sampled_relative_fluctuation(N) for N in Ns_s]
    for N, r in zip(Ns_s, rel):
        print(f"  sampled canonical energies, N = {N:5d}: sigma_E/<E> = {r:.4e} (exact {math.sqrt(2 / (3 * N)):.4e})")
    ax.loglog(Ns_s, rel, "o", color=st.VERMILION, label="sampled canonical energies")
    NA = 6.022e23
    ax.loglog([NA], [analyze_system_fluctuations(int(NA))["relative_fluctuation"]], "s", color=st.GREEN, ms=9,
              label="one mole")
    ax.set_xlabel("number of particles $N$")
    ax.set_ylabel(r"relative fluctuation $\sigma_E/\langle E\rangle$")
    ax.legend(loc="lower left", fontsize=10)
    fig.tight_layout()
    st.save(fig, "toolbox_ensemble_fluctuations")


if __name__ == "__main__":
    main()
