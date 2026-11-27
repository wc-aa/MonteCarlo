"""Toolbox of Section 9.2.6: weights, proposals, and detailed balance.

Convention: d = 0 for HA and d = 1 for A-. The energy beta_delta_u is the
effective difference (A- minus HA) in units of k_B T, already calibrated with the
reference compound. 
"""

from __future__ import annotations

import math
import random


LN10 = math.log(10.0)


def log_weight(d: int, pH: float, pKa_ref: float, beta_delta_u: float = 0.0) -> float:
    """Logarithm of the unnormalized weight for d in {0, 1}."""
    if d not in (0, 1):
        raise ValueError("d must be 0 (HA) or 1 (A-)")
    return d * (LN10 * (pH - pKa_ref) - beta_delta_u)


def exact_fraction(pH: float, pKa_ref: float, beta_delta_u: float = 0.0) -> float:
    """Exact probability of the deprotonated state."""
    log_ratio = log_weight(1, pH, pKa_ref, beta_delta_u)
    if log_ratio >= 0.0:
        return 1.0 / (1.0 + math.exp(-log_ratio))
    ratio = math.exp(log_ratio)
    return ratio / (1.0 + ratio)


def acceptance(
    old: int,
    new: int,
    pH: float,
    pKa_ref: float,
    beta_delta_u: float,
    q_new_given_old: float,
    q_old_given_new: float,
) -> float:
    """Metropolis-Hastings acceptance, including the reverse/forward proposal ratio."""
    if old == new:
        return 1.0
    if min(q_new_given_old, q_old_given_new) <= 0.0:
        raise ValueError("Forward and reverse proposals must be positive")
    log_ratio = (
        log_weight(new, pH, pKa_ref, beta_delta_u)
        - log_weight(old, pH, pKa_ref, beta_delta_u)
        + math.log(q_old_given_new)
        - math.log(q_new_given_old)
    )
    return 1.0 if log_ratio >= 0.0 else math.exp(log_ratio)


def weighted_flows(
    pH: float,
    pKa_ref: float,
    beta_delta_u: float,
    q_flip: tuple[float, float],
) -> tuple[float, float]:
    """Exact equilibrium fluxes HA->A- and A-->HA."""
    pi_1 = exact_fraction(pH, pKa_ref, beta_delta_u)
    pi = (1.0 - pi_1, pi_1)
    a_01 = acceptance(0, 1, pH, pKa_ref, beta_delta_u, q_flip[0], q_flip[1])
    a_10 = acceptance(1, 0, pH, pKa_ref, beta_delta_u, q_flip[1], q_flip[0])
    return pi[0] * q_flip[0] * a_01, pi[1] * q_flip[1] * a_10


def simulate(
    pH: float,
    pKa_ref: float,
    beta_delta_u: float,
    q_flip: tuple[float, float],
    steps: int = 300_000,
    burn_in: int = 5_000,
    seed: int = 902,
) -> tuple[float, float]:
    """Simulates the site and estimates the mean and its block error."""
    rng = random.Random(seed)
    state = 0
    samples: list[int] = []
    for step in range(steps + burn_in):
        if rng.random() < q_flip[state]:
            new = 1 - state
            alpha = acceptance(
                state,
                new,
                pH,
                pKa_ref,
                beta_delta_u,
                q_flip[state],
                q_flip[new],
            )
            if rng.random() < alpha:
                state = new
        if step >= burn_in:
            samples.append(state)

    block_size = 1_000
    blocks = [
        sum(samples[i : i + block_size]) / block_size
        for i in range(0, len(samples), block_size)
        if len(samples[i : i + block_size]) == block_size
    ]
    mean = sum(blocks) / len(blocks)
    variance = sum((value - mean) ** 2 for value in blocks) / (len(blocks) - 1)
    standard_error = math.sqrt(variance / len(blocks))
    return mean, standard_error


def self_test() -> None:
    """Deterministic tests of the ideal limit and of detailed balance."""
    for pH in (2.0, 4.0, 5.0, 6.0, 8.0):
        pKa = 5.0
        expected = 1.0 / (1.0 + 10.0 ** (pKa - pH))
        assert math.isclose(exact_fraction(pH, pKa), expected, rel_tol=1e-13)
        for q_flip in ((0.5, 0.5), (0.8, 0.2)):
            forward, reverse = weighted_flows(pH, pKa, 0.0, q_flip)
            assert math.isclose(forward, reverse, rel_tol=1e-13, abs_tol=1e-15)


if __name__ == "__main__":
    self_test()
    print("Ideal site: pKa_ref = 5, beta*DeltaU_env = 0")
    print("3 x 10^5 steps per chain; errors from blocks of 1000 steps")
    print("pH   exact     symmetric (0.5, 0.5)    asymmetric (0.8, 0.2)")
    for index, pH in enumerate((3.0, 4.0, 5.0, 6.0, 7.0)):
        exact = exact_fraction(pH, 5.0)
        sym, sym_se = simulate(pH, 5.0, 0.0, (0.5, 0.5), seed=902 + index)
        asym, asym_se = simulate(pH, 5.0, 0.0, (0.8, 0.2), seed=1902 + index)
        print(f"{pH:3.1f}  {exact:8.5f}  {sym:8.5f} +/- {sym_se:7.5f}   {asym:8.5f} +/- {asym_se:7.5f}")
    for label, q_flip in (("symmetric", (0.5, 0.5)), ("asymmetric", (0.8, 0.2))):
        forward, reverse = weighted_flows(6.0, 5.0, 0.0, q_flip)
        print(f"Fluxes at pH 6, {label}: forward = {forward:.12f}, reverse = {reverse:.12f}")
