#!/usr/bin/env python3
"""
Toolbox (Section 2.3.5): Volume move in the isothermal-isobaric (NPT) ensemble.
Evaluates the Metropolis acceptance criterion with the Jacobian factor in reduced coordinates.
For a symmetric proposal in ln V (Equation 2.35):
P_acc = min[1, exp(-beta (Delta U + P Delta V) + (N + 1) ln(V'/V))]
For a symmetric proposal in V the exponent of the volume ratio is N instead of N + 1.
(The original script proposed in ln V but used N, which breaks detailed balance by a
factor V'/V per move.)
"""

import math
import random


def npt_volume_acceptance(N, V_old, V_new, delta_U, P_ext, T, k_B=1.0, log_volume_proposal=True):
    beta = 1.0 / (k_B * T)
    delta_V = V_new - V_old

    # Full exponent: -beta [Delta U + P Delta V] + (N + 1) ln(V'/V) for steps in ln V
    exponent = N + 1 if log_volume_proposal else N
    arg = -beta * (delta_U + P_ext * delta_V) + exponent * math.log(V_new / V_old)

    if arg > 0.0:
        return 1.0
    else:
        return math.exp(arg)


def try_volume_change(N=100, V_current=1000.0, P_ext=1.0, T=1.0, delta_lnV_max=0.05, seed=42):
    random.seed(seed)

    # Propose a change in ln V: ln V' = ln V + xi, xi in [-delta, delta]
    xi = random.uniform(-delta_lnV_max, delta_lnV_max)
    V_trial = V_current * math.exp(xi)

    # Ideal gas without interactions: Delta U = 0
    delta_U = 0.0

    p_acc = npt_volume_acceptance(N, V_current, V_trial, delta_U, P_ext, T)
    accepted = random.random() < p_acc

    return {
        "V_current": V_current,
        "V_trial": V_trial,
        "P_acc": p_acc,
        "accepted": accepted,
    }


def ideal_gas_npt_chain(N=10, P_ext=1.0, T=1.0, delta_lnV_max=0.3, n_steps=400000, n_burn=20000, seed=1):
    """NPT Markov chain of the ideal gas (Delta U = 0) with steps in ln V.
    The exact average is <V> = (N + 1) k_B T / P for this ensemble."""
    random.seed(seed)
    V, total, count = N * T / P_ext, 0.0, 0
    for step in range(n_steps):
        V_trial = V * math.exp(random.uniform(-delta_lnV_max, delta_lnV_max))
        if random.random() < npt_volume_acceptance(N, V, V_trial, 0.0, P_ext, T):
            V = V_trial
        if step >= n_burn:
            total += V; count += 1
    return total / count


def main():
    # Ideal-gas equilibrium: V_eq = N k_B T / P = 100 * 1.0 * 1.0 / 1.0 = 100
    # If V is too large (V = 150), an expansion attempt must have a low P_acc
    res = try_volume_change(N=100, V_current=150.0, P_ext=1.0, T=1.0, delta_lnV_max=0.08)
    print(f"NPT proposal from V = {res['V_current']:.1f} to V' = {res['V_trial']:.1f}:")
    print(f"  P_acc = {res['P_acc']:.4f} | Accepted: {res['accepted']}")
    assert 0.0 <= res["P_acc"] <= 1.0, "Acceptance probability out of range"
    v_mean = ideal_gas_npt_chain()
    print(f"Ideal-gas NPT chain (N = 10): <V> = {v_mean:.3f}, exact (N + 1) k_B T / P = 11")
    assert abs(v_mean - 11.0) < 0.15, "The NPT chain does not reproduce the ideal-gas average volume"
    print("NPT acceptance check completed.")


if __name__ == "__main__":
    main()
