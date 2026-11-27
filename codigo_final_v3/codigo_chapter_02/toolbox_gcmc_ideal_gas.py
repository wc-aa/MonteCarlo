#!/usr/bin/env python3
"""
Toolbox (Section 2.4.5): Grand canonical Monte Carlo (GCMC) for the ideal gas.
Stochastic insertion and deletion of particles in a rigid box of volume V,
checking that the mean number of particles converges to <N> = z V.
"""

import random


def simulate_gcmc_ideal_gas(z=2.5, V=10.0, n_steps=100000, seed=42):
    random.seed(seed)
    # Ideal gas: Delta U = 0
    # Insertion (N -> N+1): P_acc = min[1, z V / (N + 1)]
    # Deletion  (N -> N-1): P_acc = min[1, N / (z V)]

    N = 0
    N_samples = []

    for _ in range(n_steps):
        # Insertion or deletion attempt with probability 1/2 each
        if random.random() < 0.5:
            # Insertion attempt
            p_acc = min(1.0, (z * V) / (N + 1))
            if random.random() < p_acc:
                N += 1
        else:
            # Deletion attempt
            if N > 0:
                p_acc = min(1.0, N / (z * V))
                if random.random() < p_acc:
                    N -= 1

        N_samples.append(N)

    N_mean = sum(N_samples) / len(N_samples)
    N_theory = z * V

    return {
        "N_mean_sampled": N_mean,
        "N_theory": N_theory,
        "relative_error": abs(N_mean - N_theory) / N_theory,
        "samples": N_samples,
    }


def main():
    z = 3.0
    V = 15.0
    res = simulate_gcmc_ideal_gas(z=z, V=V, n_steps=150000)
    print(f"GCMC ideal gas (activity z = {z}, volume V = {V}):")
    print(f"  <N> analytical: {res['N_theory']:.2f}")
    print(f"  <N> sampled:    {res['N_mean_sampled']:.2f}")
    print(f"  Relative error: {res['relative_error']:.2%}")
    assert res["relative_error"] < 0.02, "The grand canonical average must converge within 2%"
    print("GCMC moves validated.")
    plot_gcmc(res, z * V)


def plot_gcmc(res, mean, n_burn=2000):
    """(a) N during the first steps of the run, starting from an empty box; (b) distribution of N
    (after n_burn steps) against the Poisson distribution of the ideal gas, Section 2.4.3."""
    import math
    import matplotlib.pyplot as plt
    import mcbook_style as st
    Ns = res["samples"][n_burn:]
    m = sum(Ns) / len(Ns); var = sum((n - m) ** 2 for n in Ns) / (len(Ns) - 1)
    print(f"  after {n_burn} steps: <N> = {m:.2f}, var(N) = {var:.2f}, var/<N> = {var / m:.3f} (Poisson: 1)")
    st.apply()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.9))
    ax1.plot(res["samples"][:5000], color=st.BLUE, lw=1.0)
    ax1.axhline(mean, color=st.VERMILION, ls="--", lw=2, label=r"$zV$")
    ax1.set_xlabel("Monte Carlo step"); ax1.set_ylabel("number of particles $N$")
    ax1.set_title("(a) first 5000 steps"); ax1.legend(loc="lower right")
    lo, hi = min(Ns), max(Ns)
    counts = [0] * (hi - lo + 1)
    for n in Ns:
        counts[n - lo] += 1
    ax2.bar(range(lo, hi + 1), [c / len(Ns) for c in counts], width=0.85, color=st.SKY, alpha=0.8, label="GCMC")
    ks = list(range(lo, hi + 1))
    ax2.plot(ks, [math.exp(k * math.log(mean) - mean - math.lgamma(k + 1)) for k in ks], "o-", color=st.VERMILION,
             ms=4, lw=1.5, label="Poisson, mean $zV$")
    ax2.set_xlabel("number of particles $N$"); ax2.set_ylabel("probability")
    ax2.set_title("(b) distribution of $N$"); ax2.legend(loc="upper right", fontsize=10)
    fig.tight_layout()
    st.save(fig, "toolbox_gcmc_ideal_gas")


if __name__ == "__main__":
    main()
