"""Toolbox of Section 9.5.6: exact enumeration of a chemical and a structural variable.

Didactic model, not a physical parametrization. d = 1 is the deprotonated state;
s = 1 is an alternative structural/occupational state. The coupling J
lets protonation change the population of s.
"""

from __future__ import annotations

import math
import matplotlib.pyplot as plt
import mcbook_style as S


LN10 = math.log(10.0)


def enumerate_joint(pH: float, pKa: float, delta_struct: float, coupling: float) -> dict[str, float]:
    states = [(d, s) for d in (0, 1) for s in (0, 1)]
    log_weights = [
        d * LN10 * (pH - pKa) - delta_struct * s - coupling * d * s
        for d, s in states
    ]
    shift = max(log_weights)
    weights = [math.exp(value - shift) for value in log_weights]
    total = sum(weights)
    probabilities = [value / total for value in weights]
    mean_d = sum(p * d for p, (d, _) in zip(probabilities, states))
    mean_s = sum(p * s for p, (_, s) in zip(probabilities, states))
    mean_ds = sum(p * d * s for p, (d, s) in zip(probabilities, states))
    return {
        "alpha": mean_d,
        "structure": mean_s,
        "covariance": mean_ds - mean_d * mean_s,
        "normalization": sum(probabilities),
    }


def self_test() -> None:
    for pH in (2.0, 5.0, 8.0):
        independent = enumerate_joint(pH, 5.0, 2.0, 0.0)
        expected_structure = 1.0 / (1.0 + math.exp(2.0))
        assert math.isclose(independent["structure"], expected_structure, rel_tol=1e-13)
        assert math.isclose(independent["covariance"], 0.0, abs_tol=1e-14)
        assert math.isclose(independent["normalization"], 1.0, abs_tol=1e-14)


def plot() -> None:
    """Figure 9.12: populations against pH with and without coupling (pKa = 5, Delta = 2, J = -4)."""
    S.apply()
    pH = [2.0 + 0.02 * i for i in range(301)]
    coupled = [enumerate_joint(p, 5.0, 2.0, -4.0) for p in pH]
    free = [enumerate_joint(p, 5.0, 2.0, 0.0) for p in pH]
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.plot(pH, [c["alpha"] for c in coupled], "-", color=S.BLUE, label=r"deprotonated, $\langle d \rangle$")
    ax.plot(pH, [c["structure"] for c in coupled], "-", color=S.VERMILION, label=r"$P(s=1)$, $J = -4\,k_BT$")
    ax.plot(pH, [c["structure"] for c in free], "--", color=S.GREY, label=r"$P(s=1)$, $J = 0$")
    ax.set_xlabel("pH"); ax.set_ylabel("population")
    ax.set_xlim(2, 8); ax.set_ylim(-0.02, 1.02)
    ax.legend(loc="upper left")
    fig.tight_layout()
    S.save(fig, "fig_9_joint_distribution")


if __name__ == "__main__":
    self_test()
    print("pKa = 5, Delta_struct = 2 k_B T")
    print("pH   alpha     P(s=1)    cov(d,s)   [J = -4 k_B T]    P(s=1) [J = 0]")
    for pH in (2.0, 4.0, 5.0, 6.0, 8.0):
        row = enumerate_joint(pH, 5.0, 2.0, -4.0)
        free = enumerate_joint(pH, 5.0, 2.0, 0.0)
        print(f"{pH:3.1f}  {row['alpha']:.5f}  {row['structure']:.5f}  {row['covariance']:.5f}"
              f"                    {free['structure']:.5f}")
    plot()
