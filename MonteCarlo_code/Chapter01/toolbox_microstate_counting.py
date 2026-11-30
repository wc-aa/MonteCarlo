#!/usr/bin/env python3
"""
Toolbox (Section 1.2.5): Exact combinatorial counting of microstates and Boltzmann entropy.
Computes the multiplicity Omega(n_L), its probability, and the entropy S = k_B ln Omega
for N particles in a box divided into two halves.
"""

import math


def compute_microstate_distribution(N_particles):
    k_B = 1.380649e-23  # J / K
    total_microstates = 2**N_particles
    distribution = []

    max_omega = -1
    equilibrium_state = None

    for n_L in range(N_particles + 1):
        omega = math.comb(N_particles, n_L)
        prob = omega / total_microstates
        s_boltzmann = k_B * math.log(omega) if omega > 0 else 0.0

        entry = {
            "n_L": n_L,
            "n_R": N_particles - n_L,
            "multiplicity_Omega": omega,
            "probability": prob,
            "entropy_J_K": s_boltzmann,
        }
        distribution.append(entry)

        if omega > max_omega:
            max_omega = omega
            equilibrium_state = entry

    return {
        "N": N_particles,
        "total_microstates": total_microstates,
        "equilibrium_state": equilibrium_state,
        "distribution": distribution,
    }


def main():
    N = 50
    res = compute_microstate_distribution(N)
    eq = res["equilibrium_state"]
    print(f"System of N = {N} particles in a divided box:")
    print(f"  Total number of microstates: 2^{N} = {res['total_microstates']:.4e}")
    print(f"  Most probable macrostate: n_L = {eq['n_L']}, n_R = {eq['n_R']}")
    print(f"  Maximum multiplicity Omega_max: {eq['multiplicity_Omega']:.4e}")
    print(f"  Equilibrium probability:        {eq['probability'] * 100:.2f}%")
    print(f"  Maximum entropy S/k_B:          {eq['entropy_J_K'] / 1.380649e-23:.2f}")
    assert eq["n_L"] == N // 2, "The maximum must correspond to the symmetric distribution"
    print("Statistical check completed successfully.")
    plot_distributions(N)


def plot_distributions(N_entropy, N_list=(10, 50, 500)):
    """(a) Exact probability of the macrostate n_L/N for several N, scaled by N, against the
    Gaussian limit of Equation (1.24); (b) entropy of the most probable macrostate compared with
    the entropy of all 2^N microstates, ln Omega(N/2) / (N ln 2), as N grows."""
    import matplotlib.pyplot as plt
    import mcbook_style as st
    st.apply()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.9))
    for N, c in zip(N_list, (st.BLUE, st.VERMILION, st.GREEN)):
        d = compute_microstate_distribution(N)["distribution"]
        ax1.plot([e["n_L"] / N for e in d], [N * e["probability"] for e in d], "o-", color=c, ms=3.5, lw=1.8,
                 label=f"$N = {N}$")
        sig = math.sqrt(N) / 2
        xs = [i / 400 for i in range(401)]
        ax1.plot(xs, [N * math.exp(-(x * N - N / 2) ** 2 / (2 * sig ** 2)) / math.sqrt(2 * math.pi * sig ** 2) for x in xs],
                 "--", color=st.BLACK, lw=1.0)
        print(f"  N = {N:4d}: P(n_L = N/2) = {d[N // 2]['probability']:.4f}, Gaussian (1.24): "
              f"{1 / math.sqrt(2 * math.pi * sig ** 2):.4f}, std of n_L/N = {0.5 / math.sqrt(N):.4f}")
    ax1.plot([], [], "--", color=st.BLACK, lw=1.0, label="Gaussian limit")
    ax1.set_xlabel(r"fraction in the left half, $n_L/N$")
    ax1.set_ylabel(r"$N\,P(n_L)$")
    ax1.set_title("(a) macrostate probability")
    ax1.legend(loc="upper left", fontsize=10)
    Ns = [2, 4, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000]
    ratio = [math.log(math.comb(N, N // 2)) / (N * math.log(2)) for N in Ns]
    for N, r in zip(Ns, ratio):
        if N in (10, 50, 1000, 10000):
            print(f"  N = {N:5d}: ln Omega(N/2) / (N ln 2) = {r:.4f}")
    ax2.semilogx(Ns, ratio, "o-", color=st.VERMILION)
    ax2.axhline(1.0, color=st.GREEN, ls=":", lw=2)
    ax2.set_ylim(0, 1.05)
    ax2.set_xlabel("number of particles $N$")
    ax2.set_ylabel(r"$\ln\Omega(N/2)\,/\,\ln 2^N$")
    ax2.set_title("(b) entropy of the most probable macrostate")
    fig.tight_layout()
    st.save(fig, "toolbox_microstate_counting")


if __name__ == "__main__":
    main()
