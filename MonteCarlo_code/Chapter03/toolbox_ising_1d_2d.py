#!/usr/bin/env python3
"""
Toolbox (Section 3.5.5): 1D and 2D Ising models (exact solutions and MC validation).
1. 1D Ising: no finite-temperature transition; exact internal energy <E>/N = -J tanh(beta J).
2. 2D Ising: Onsager's critical temperature T_c = 2 J / (k_B ln(1 + sqrt(2))) = 2.269 J/k_B,
   and Yang's spontaneous magnetization M = [1 - sinh^(-4)(2 beta J)]^(1/8) for T < T_c.
"""

import math
import random


def exact_energy_ising_1d(J=1.0, T=1.0, k_B=1.0):
    beta = 1.0 / (k_B * T)
    return -J * math.tanh(beta * J)


def exact_magnetization_ising_2d(J=1.0, T=1.0, k_B=1.0):
    T_c = 2.0 * J / (k_B * math.log(1.0 + math.sqrt(2.0)))
    if T >= T_c:
        return 0.0
    beta = 1.0 / (k_B * T)
    arg = 1.0 / (math.sinh(2.0 * beta * J)**4)
    if arg >= 1.0:
        return 0.0
    return (1.0 - arg)**(0.125)


def simulate_ising_1d(N=100, J=1.0, T=1.5, k_B=1.0, n_sweeps=1000, seed=42):
    random.seed(seed)
    beta = 1.0 / (k_B * T)
    spins = [1 if random.random() < 0.5 else -1 for _ in range(N)]

    E_samples = []

    for _ in range(n_sweeps):
        for _ in range(N):
            i = random.randrange(N)
            s_i = spins[i]
            neighbors = spins[(i + 1) % N] + spins[(i - 1) % N]
            delta_E = 2.0 * J * s_i * neighbors

            p_acc = min(1.0, math.exp(-beta * delta_E)) if delta_E > 0 else 1.0
            if random.random() < p_acc:
                spins[i] = -s_i

        # Total energy
        E = -J * sum(spins[i] * spins[(i + 1) % N] for i in range(N))
        E_samples.append(E / N)

    prod = E_samples[len(E_samples) // 3:]
    E_mean = sum(prod) / len(prod)
    E_exact = exact_energy_ising_1d(J=J, T=T, k_B=k_B)
    # statistical error of the mean from 10 block averages (successive sweeps are correlated)
    m = len(prod) // 10
    blocks = [sum(prod[k*m:(k+1)*m]) / m for k in range(10)]
    bm = sum(blocks) / 10
    E_error = math.sqrt(sum((b - bm)**2 for b in blocks) / 9 / 10)

    return {
        "E_mean": E_mean,
        "E_error": E_error,
        "E_exact": E_exact,
        "relative_error": abs(E_mean - E_exact) / abs(E_exact),
    }


def main():
    res_1d = simulate_ising_1d(N=120, J=1.0, T=1.5)
    print("1D Ising model (J = 1.0, T = 1.5):")
    print(f"  <E>/N exact (transfer matrix): {res_1d['E_exact']:.4f} J")
    print(f"  <E>/N Monte Carlo:             {res_1d['E_mean']:.4f} +/- {res_1d['E_error']:.4f} J")
    print(f"  Relative error:                {res_1d['relative_error']:.2%}")
    assert res_1d["relative_error"] < 0.05, "The 1D simulation must converge to the exact solution"

    # Onsager critical temperature in 2D
    T_c = 2.0 / math.log(1.0 + math.sqrt(2.0))
    m_1_8 = exact_magnetization_ising_2d(T=1.8)
    m_2_5 = exact_magnetization_ising_2d(T=2.5)
    print("2D Ising model (Onsager and Yang):")
    print(f"  Onsager T_c: {T_c:.4f} J / k_B")
    print(f"  Spontaneous magnetization at T=1.8 (< T_c): {m_1_8:.4f}")
    print(f"  Spontaneous magnetization at T=2.5 (> T_c): {m_2_5:.4f}")
    assert m_1_8 > 0.80 and m_2_5 == 0.0, "Yang's formula must capture the spontaneous transition"
    print("1D and 2D Ising models validated.")
    plot_benchmarks(T_c)


def plot_benchmarks(T_c):
    """(a) 1D chain: Monte Carlo energy against -J tanh(beta J); (b) 2D: Yang's spontaneous magnetization."""
    import matplotlib.pyplot as plt
    import mcbook_style as st
    st.apply()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.9))
    Ts = [0.75 + 0.25 * i for i in range(14)]
    sims = [simulate_ising_1d(N=120, T=t, n_sweeps=4000, seed=11) for t in Ts]
    fine = [0.3 + 0.01 * i for i in range(371)]
    ax1.plot(fine, [exact_energy_ising_1d(T=t) for t in fine], color=st.VERMILION, label=r"exact, $-J\tanh(\beta J)$")
    ax1.errorbar(Ts, [s["E_mean"] for s in sims], yerr=[s["E_error"] for s in sims], fmt="o", color=st.BLUE, ms=5,
                 capsize=2, label="Monte Carlo, $N = 120$")
    ax1.set_xlabel(r"$k_BT/J$"); ax1.set_ylabel(r"$\langle E\rangle/NJ$")
    ax1.set_title("(a) 1D chain: energy"); ax1.legend(loc="lower right", fontsize=10)
    dev = max(abs(s["E_mean"] - s["E_exact"]) / s["E_error"] for s in sims)
    print(f"  1D scan, k_B T/J = 0.75-4.0: largest deviation = {dev:.1f} standard errors")
    fine2 = [0.5 + 0.005 * i for i in range(501)]
    ax2.plot(fine2, [exact_magnetization_ising_2d(T=t) for t in fine2], color=st.BLUE, label="Yang")
    ax2.axvline(T_c, color=st.GREY, ls="--", lw=1.2)
    ax2.text(T_c + 0.05, 0.85, r"$T_c$", color=st.GREY)
    ax2.set_xlabel(r"$k_BT/J$"); ax2.set_ylabel(r"$M_0/N$")
    ax2.set_title("(b) 2D lattice: spontaneous magnetization")
    fig.tight_layout()
    st.save(fig, "toolbox_ising_1d_2d")


if __name__ == "__main__":
    main()
