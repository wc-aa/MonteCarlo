#!/usr/bin/env python3
"""
Toolbox (Section 1.4.4): Numerical check of the ergodic hypothesis.
Compares the time average of a Metropolis Monte Carlo chain with the analytical
canonical ensemble average for a harmonic oscillator.
"""

import math
import random


def potential_energy(x, k=1.0):
    return 0.5 * k * (x**2)


def theoretical_ensemble_average(T, k_B=1.0, k=1.0):
    # Equipartition for the coordinate: <0.5 k x^2> = 0.5 k_B T  =>  <x^2> = k_B T / k
    # Mean potential energy: <U> = 0.5 k_B T
    return {
        "x2_ensemble": (k_B * T) / k,
        "U_ensemble": 0.5 * k_B * T,
    }


def simulate_monte_carlo_chain(T, n_steps=200000, delta_max=3.0, seed=42, n_blocks=50, record=False):
    random.seed(seed)
    k_B = 1.0
    beta = 1.0 / (k_B * T)
    k = 1.0

    x = 0.5
    u_current = potential_energy(x, k)

    # Burn-in
    for _ in range(10000):
        x_trial = x + random.uniform(-delta_max, delta_max)
        u_trial = potential_energy(x_trial, k)
        delta_u = u_trial - u_current
        if delta_u < 0 or random.random() < math.exp(-beta * delta_u):
            x = x_trial
            u_current = u_trial

    sum_x2 = 0.0
    sum_U = 0.0
    accepted = 0
    block_len = n_steps // n_blocks
    block_U, block_sum = [], 0.0
    xs, running_U = [], []          # recorded only for the figure (record=True)

    for step in range(n_steps):
        x_trial = x + random.uniform(-delta_max, delta_max)
        u_trial = potential_energy(x_trial, k)
        delta_u = u_trial - u_current
        if delta_u < 0 or random.random() < math.exp(-beta * delta_u):
            x = x_trial
            u_current = u_trial
            accepted += 1

        sum_x2 += x**2
        sum_U += u_current
        block_sum += u_current
        if record:
            xs.append(x)
            if (step + 1) % 500 == 0:
                running_U.append((step + 1, sum_U / (step + 1)))
        if (step + 1) % block_len == 0:
            block_U.append(block_sum / block_len)
            block_sum = 0.0

    # Statistical error of <U> from block averages (the samples of a Markov chain are correlated)
    mean_b = sum(block_U) / len(block_U)
    var_b = sum((b - mean_b) ** 2 for b in block_U) / (len(block_U) - 1)
    out = {
        "x2_sampled": sum_x2 / n_steps,
        "U_sampled": sum_U / n_steps,
        "U_error": math.sqrt(var_b / len(block_U)),
        "acceptance_rate": accepted / n_steps,
    }
    if record:
        out["x"], out["running_U"] = xs, running_U
    return out


def main():
    T = 1.5
    ens = theoretical_ensemble_average(T)
    mc = simulate_monte_carlo_chain(T, n_steps=250000, record=True)

    print(f"Ergodicity / canonical sampling check (T = {T}):")
    print(f"  <x^2> ensemble: {ens['x2_ensemble']:.4f} | <x^2> sampled: {mc['x2_sampled']:.4f}")
    print(f"  <U>   ensemble: {ens['U_ensemble']:.4f} | <U>   sampled: {mc['U_sampled']:.4f}")
    print(f"  Acceptance rate: {mc['acceptance_rate'] * 100:.1f}%")

    dev = abs(mc["U_sampled"] - ens["U_ensemble"])
    print(f"  <U> deviation: {dev:.4f} (statistical error {mc['U_error']:.4f})")
    assert dev < 3.0 * mc["U_error"], "The chain average must agree with the ensemble average within its error"
    print("Convergence and ergodicity checked numerically.")
    plot_chain(mc, ens, T)


def plot_chain(mc, ens, T):
    """(a) Histogram of the sampled coordinate against the canonical density;
    (b) running average of U against the ensemble value."""
    import matplotlib.pyplot as plt
    import mcbook_style as st
    st.apply()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.9))
    ax1.hist(mc["x"], bins=80, density=True, color=st.SKY, alpha=0.75, label="Monte Carlo chain")
    grid = [-6 + 12 * i / 400 for i in range(401)]
    ax1.plot(grid, [math.exp(-g * g / (2 * T)) / math.sqrt(2 * math.pi * T) for g in grid],
             color=st.VERMILION, label=r"$e^{-\beta U(x)}/Z$")
    ax1.set_xlim(-6, 6)
    ax1.set_xlabel("coordinate $x$")
    ax1.set_ylabel("probability density")
    ax1.set_title("(a) sampled distribution")
    ax1.legend(loc="upper left", fontsize=10)
    steps, run = zip(*mc["running_U"])
    ax2.plot(steps, run, color=st.BLUE, label="running average")
    ax2.axhline(ens["U_ensemble"], color=st.VERMILION, ls="--", lw=2, label=r"$k_BT/2$")
    ax2.fill_between(steps, ens["U_ensemble"] - mc["U_error"], ens["U_ensemble"] + mc["U_error"],
                     color=st.VERMILION, alpha=0.15, lw=0, label="final error bar")
    ax2.set_xscale("log")
    ax2.set_xlabel("Monte Carlo steps")
    ax2.set_ylabel(r"$\langle U \rangle$")
    ax2.set_title("(b) convergence of the time average")
    ax2.legend(loc="upper right", fontsize=10)
    fig.tight_layout()
    st.save(fig, "toolbox_ergodicity_sampling")


if __name__ == "__main__":
    main()
