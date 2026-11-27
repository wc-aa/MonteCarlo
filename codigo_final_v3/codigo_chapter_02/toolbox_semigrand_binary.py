#!/usr/bin/env python3
"""
Toolbox (Section 2.5.3): Semi-grand canonical ensemble for a binary mixture (A and B).
Identity-swap moves (A <-> B) at fixed N and V under an imposed chemical
potential difference Delta_mu = mu_B - mu_A.
"""

import math
import random


def simulate_semigrand_ideal(N_total=100, delta_mu=0.5, T=1.0, n_steps=80000, seed=42):
    random.seed(seed)
    beta = 1.0 / T

    # Ideal mixture: Delta U = 0
    # A -> B: P_acc = min[1, (N_A / (N_B + 1)) exp(beta delta_mu)]
    # B -> A: P_acc = min[1, (N_B / (N_A + 1)) exp(-beta delta_mu)]

    N_A = N_total // 2
    N_B = N_total - N_A

    x_B_samples = []

    for _ in range(n_steps):
        # Choose the direction of the identity change at random
        if random.random() < 0.5:
            # Attempt A -> B
            if N_A > 0:
                p_acc = min(1.0, (N_A / (N_B + 1.0)) * math.exp(beta * delta_mu))
                if random.random() < p_acc:
                    N_A -= 1
                    N_B += 1
        else:
            # Attempt B -> A
            if N_B > 0:
                p_acc = min(1.0, (N_B / (N_A + 1.0)) * math.exp(-beta * delta_mu))
                if random.random() < p_acc:
                    N_B -= 1
                    N_A += 1

        x_B_samples.append(N_B / N_total)

    x_B_mean = sum(x_B_samples) / len(x_B_samples)

    # Ideal mixture: x_B / x_A = exp(beta delta_mu)  =>  x_B = 1 / (1 + exp(-beta delta_mu))
    x_B_theory = 1.0 / (1.0 + math.exp(-beta * delta_mu))

    return {
        "x_B_sampled": x_B_mean,
        "x_B_theory": x_B_theory,
        "relative_error": abs(x_B_mean - x_B_theory) / x_B_theory,
    }


def main():
    delta_mu = 0.8
    T = 1.0
    res = simulate_semigrand_ideal(N_total=100, delta_mu=delta_mu, T=T)
    print(f"Ideal semi-grand canonical (Delta mu = {delta_mu}, T = {T}):")
    print(f"  Mole fraction x_B, theory:  {res['x_B_theory']:.4f}")
    print(f"  Mole fraction x_B, sampled: {res['x_B_sampled']:.4f}")
    print(f"  Relative error:             {res['relative_error']:.2%}")
    assert res["relative_error"] < 0.03, "Semi-grand canonical mole fraction must converge"
    print("Semi-grand canonical test passed.")


if __name__ == "__main__":
    main()
