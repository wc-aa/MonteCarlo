#!/usr/bin/env python3
"""
Toolbox (Section 3.1.4): Monte Carlo simulation of the ideal gas in the NPT and muVT ensembles.
Numerical check against the analytical limits:
- NPT:  <V> = (N + 1) k_B T / P  and volume fluctuations sigma_V^2 / <V>^2 = 1 / (N + 1)  (Equations 3.17-3.18;
  the original script compared with the large-N approximations N k_B T / P and 1 / N)
- muVT: <N> = z V  and  sigma_N^2 / <N> = 1
"""

import math
import random


def simulate_ideal_gas_npt(N=100, P=1.0, T=1.0, k_B=1.0, n_steps=60000, seed=42):
    random.seed(seed)
    beta = 1.0 / (k_B * T)
    V = N * k_B * T / P  # start close to equilibrium
    delta_lnV = 0.05

    V_samples = []

    for _ in range(n_steps):
        # Proposal in ln V
        xi = random.uniform(-delta_lnV, delta_lnV)
        V_trial = V * math.exp(xi)

        # Delta U = 0 for the ideal gas
        delta_V = V_trial - V
        arg = -beta * P * delta_V + (N + 1) * math.log(V_trial / V)
        p_acc = min(1.0, math.exp(arg)) if arg < 0.0 else 1.0

        if random.random() < p_acc:
            V = V_trial

        V_samples.append(V)

    # Discard the initial burn-in
    prod = V_samples[len(V_samples) // 4:]
    V_mean = sum(prod) / len(prod)
    var_V = sum((v - V_mean)**2 for v in prod) / len(prod)
    V_theory = (N + 1) * k_B * T / P

    return {
        "V_mean": V_mean,
        "V_theory": V_theory,
        "error_V": abs(V_mean - V_theory) / V_theory,
        "var_V_relative": var_V / (V_mean**2),
        "var_V_theory": 1.0 / (N + 1),
        "samples": prod,
    }


def simulate_ideal_gas_muvt(z=2.0, V=25.0, n_steps=60000, seed=42):
    random.seed(seed)
    N = int(z * V)
    N_samples = []

    for _ in range(n_steps):
        if random.random() < 0.5:
            # Insertion
            p_acc = min(1.0, (z * V) / (N + 1))
            if random.random() < p_acc:
                N += 1
        else:
            # Deletion
            if N > 0:
                p_acc = min(1.0, N / (z * V))
                if random.random() < p_acc:
                    N -= 1
        N_samples.append(N)

    prod = N_samples[len(N_samples) // 4:]
    N_mean = sum(prod) / len(prod)
    var_N = sum((n - N_mean)**2 for n in prod) / len(prod)
    N_theory = z * V

    return {
        "N_mean": N_mean,
        "N_theory": N_theory,
        "error_N": abs(N_mean - N_theory) / N_theory,
        "var_N": var_N,
        "fano_factor": var_N / N_mean,  # ~1 for Poisson statistics
        "samples": prod,
    }


def main():
    res_npt = simulate_ideal_gas_npt(N=100, P=2.0, T=1.0)
    print("Ideal gas NPT (N=100, P=2.0, T=1.0):")
    print(f"  <V> theory = {res_npt['V_theory']:.2f} | sampled = {res_npt['V_mean']:.2f} | error = {res_npt['error_V']:.2%}")
    print(f"  sigma_V^2/<V>^2 = {res_npt['var_V_relative']:.4f} | 1/(N+1) = {res_npt['var_V_theory']:.4f}")
    assert res_npt["error_V"] < 0.03, "NPT volume convergence out of tolerance"

    res_mu = simulate_ideal_gas_muvt(z=2.5, V=20.0)
    print("Ideal gas muVT (z=2.5, V=20.0):")
    print(f"  <N> theory = {res_mu['N_theory']:.2f} | sampled = {res_mu['N_mean']:.2f} | Fano (sigma_N^2/<N>) = {res_mu['fano_factor']:.2f}")
    assert res_mu["error_N"] < 0.03, "muVT particle-number convergence out of tolerance"
    assert abs(res_mu["fano_factor"] - 1.0) < 0.15, "Poisson statistics not reproduced"
    print("Ideal gas in NPT and muVT validated.")
    plot_distributions(res_npt, res_mu, N=100, P=2.0, T=1.0, zV=50.0)


def plot_distributions(npt, muvt, N, P, T, zV):
    """(a) Histogram of V in NPT against the exact density ~ V^N exp(-beta P V);
    (b) histogram of N in muVT against the Poisson distribution of mean zV."""
    import matplotlib.pyplot as plt
    import mcbook_style as st
    st.apply()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.9))
    ax1.hist(npt["samples"], bins=50, density=True, color=st.SKY, alpha=0.8, label="NPT chain")
    b = P / T
    vs = [30 + 0.25 * i for i in range(161)]
    dens = [math.exp(N * math.log(v) - b * v + (N + 1) * math.log(b) - math.lgamma(N + 1)) for v in vs]
    ax1.plot(vs, dens, color=st.VERMILION, label=r"$\propto V^N e^{-\beta PV}$")
    ax1.set_xlabel("volume $V$"); ax1.set_ylabel("probability density")
    ax1.set_title("(a) NPT: volume"); ax1.legend(loc="upper right", fontsize=10)
    Ns = muvt["samples"]; lo, hi = min(Ns), max(Ns)
    cnt = [0] * (hi - lo + 1)
    for n in Ns:
        cnt[n - lo] += 1
    ax2.bar(range(lo, hi + 1), [c / len(Ns) for c in cnt], width=0.85, color=st.SKY, alpha=0.8, label=r"$\mu VT$ chain")
    ks = list(range(lo, hi + 1))
    ax2.plot(ks, [math.exp(k * math.log(zV) - zV - math.lgamma(k + 1)) for k in ks], "o-", color=st.VERMILION, ms=4, lw=1.5,
             label="Poisson, mean $zV$")
    ax2.set_xlabel("number of particles $N$"); ax2.set_ylabel("probability")
    ax2.set_title(r"(b) $\mu VT$: particle number"); ax2.legend(loc="upper right", fontsize=10)
    fig.tight_layout()
    st.save(fig, "toolbox_ideal_gas_ensembles")


if __name__ == "__main__":
    main()
