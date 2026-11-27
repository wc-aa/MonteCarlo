#!/usr/bin/env python3
"""
Toolbox (Section 2.1.4): One-dimensional Metropolis-Hastings algorithm.
Importance sampling of a continuous Boltzmann distribution pi(x) ~ exp(-beta U(x))
in a bistable double-well potential: U(x) = (x^2 - 1)^2.
"""

import math
import random


def double_well_potential(x):
    return (x**2 - 1.0) ** 2


def simulate_metropolis_1d(T=1.0, n_steps=200000, delta=2.0, seed=42):
    random.seed(seed)
    k_B = 1.0
    beta = 1.0 / (k_B * T)

    x = 0.0
    u_current = double_well_potential(x)

    # Equilibration (burn-in)
    for _ in range(10000):
        x_trial = x + random.uniform(-delta, delta)
        u_trial = double_well_potential(x_trial)
        delta_u = u_trial - u_current
        if delta_u < 0 or random.random() < math.exp(-beta * delta_u):
            x = x_trial
            u_current = u_trial

    samples = []
    accepted = 0
    for _ in range(n_steps):
        x_trial = x + random.uniform(-delta, delta)
        u_trial = double_well_potential(x_trial)
        delta_u = u_trial - u_current

        # Metropolis criterion: P_acc = min(1, exp(-beta * delta_u))
        if delta_u < 0 or random.random() < math.exp(-beta * delta_u):
            x = x_trial
            u_current = u_trial
            accepted += 1

        samples.append(x)

    return {
        "x_mean": sum(samples) / len(samples),
        "x2_mean": sum(s**2 for s in samples) / len(samples),
        "acceptance_rate": accepted / n_steps,
        "samples": samples,
    }


def main():
    res = simulate_metropolis_1d(T=1.0, n_steps=100000)
    print("1D Metropolis sampling in a double well (T = 1.0):")
    print(f"  <x>   sampled: {res['x_mean']:.4f} (expected by symmetry: ~0.0)")
    print(f"  <x^2> sampled: {res['x2_mean']:.4f}")
    print(f"  Acceptance rate: {res['acceptance_rate']*100:.1f}%")
    assert abs(res["x_mean"]) < 0.08, "By symmetry of the double well, <x> must fluctuate around 0"
    assert 0.40 < res["acceptance_rate"] < 0.60, "Acceptance rate within the optimal range"
    print("1D Metropolis test completed successfully.")
    plot_sampling(res, T=1.0)


def exact_moments(T=1.0, n=40001, xmax=3.0):
    """<x^2> and the normalized density exp(-beta U)/Z by numerical quadrature (trapezoidal rule)."""
    h = 2 * xmax / (n - 1)
    xs = [-xmax + i * h for i in range(n)]
    w = [math.exp(-double_well_potential(x) / T) for x in xs]
    Z = h * (sum(w) - 0.5 * (w[0] + w[-1]))
    x2 = h * (sum(x * x * wi for x, wi in zip(xs, w)) - 0.5 * (xs[0] ** 2 * w[0] + xs[-1] ** 2 * w[-1])) / Z
    return x2, xs, [wi / Z for wi in w]


def plot_sampling(res, T=1.0):
    import matplotlib.pyplot as plt
    import mcbook_style as st
    x2, xs, rho = exact_moments(T)
    crossings = sum(1 for a, b in zip(res["samples"][:-1], res["samples"][1:]) if a * b < 0)
    smp = res["samples"]; nb = 50; L = len(smp) // nb
    blocks = [sum(v * v for v in smp[i * L:(i + 1) * L]) / L for i in range(nb)]
    mb = sum(blocks) / nb
    err = math.sqrt(sum((b - mb) ** 2 for b in blocks) / (nb - 1) / nb)
    print(f"  <x^2> sampled: {res['x2_mean']:.4f} +/- {err:.4f} (50 blocks) | exact (quadrature): {x2:.4f}")
    print(f"  Sign changes of x along the chain: {crossings} in {len(res['samples'])} steps")
    st.apply()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.9), gridspec_kw={"width_ratios": [1, 1.25]})
    ax1.hist(res["samples"], bins=90, range=(-2.25, 2.25), density=True, color=st.SKY, alpha=0.75, label="Metropolis chain")
    ax1.plot(xs, rho, color=st.VERMILION, label=r"$e^{-\beta U(x)}/Z$")
    ax1.set_xlim(-2.25, 2.25)
    ax1.set_xlabel("position $x$")
    ax1.set_ylabel("probability density")
    ax1.set_title("(a) sampled distribution")
    ax1.legend(loc="upper center", fontsize=10)
    n = 500
    ax2.plot(range(n), res["samples"][:n], color=st.BLUE, lw=0.8)
    ax2.axhline(1, color=st.GREY, ls="--", lw=1.2); ax2.axhline(-1, color=st.GREY, ls="--", lw=1.2)
    ax2.set_xlabel("Monte Carlo step")
    ax2.set_ylabel("position $x$")
    ax2.set_title("(b) first 500 steps of the chain")
    fig.tight_layout()
    st.save(fig, "toolbox_metropolis_1d")


if __name__ == "__main__":
    main()
