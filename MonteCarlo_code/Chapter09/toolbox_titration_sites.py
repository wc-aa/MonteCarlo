"""Toolbox of Section 9.1.4: exact references for titration (ideal sites and two coupled sites).

 The two-site model uses d_i = 1 for the deprotonated
state and an interaction J (in units of k_B T) between simultaneously
deprotonated sites.
"""

from __future__ import annotations

import itertools
import math
import matplotlib.pyplot as plt
import mcbook_style as S


LN10 = math.log(10.0)


def fraction_deprotonated(pH: float, pKa: float) -> float:
    """Deprotonated fraction of an ideal monoprotic site."""
    return 1.0 / (1.0 + 10.0 ** (pKa - pH))


def enumerate_sites(pH: float, pKas: tuple[float, ...], J: float = 0.0):
    """Enumerates microstates; J penalizes pairs of deprotonated sites."""
    states = list(itertools.product((0, 1), repeat=len(pKas)))
    log_weights = []
    for state in states:
        chemical = LN10 * sum(d * (pH - pKa) for d, pKa in zip(state, pKas))
        pair_penalty = J * sum(
            state[i] * state[j]
            for i in range(len(state))
            for j in range(i + 1, len(state))
        )
        log_weights.append(chemical - pair_penalty)

    shift = max(log_weights)
    weights = [math.exp(value - shift) for value in log_weights]
    normalization = sum(weights)
    probabilities = [weight / normalization for weight in weights]
    occupations = tuple(
        sum(probability * state[i] for state, probability in zip(states, probabilities))
        for i in range(len(pKas))
    )
    return states, probabilities, occupations


def self_test() -> None:
    """Checks that J = 0 recovers Henderson-Hasselbalch site by site."""
    pKas = (4.0, 6.0)
    for pH in (2.0, 4.0, 5.0, 6.0, 8.0):
        _, probabilities, occupations = enumerate_sites(pH, pKas, J=0.0)
        assert math.isclose(sum(probabilities), 1.0, abs_tol=1e-14)
        for observed, pKa in zip(occupations, pKas):
            expected = fraction_deprotonated(pH, pKa)
            assert math.isclose(observed, expected, rel_tol=1e-12, abs_tol=1e-12)


def plot(J: float = 2.0) -> None:
    """Figure 9.2: ideal sites and two coupled sites (pKa = 4 and 6)."""
    S.apply()
    pH = [2.0 + 0.02 * i for i in range(301)]
    ideal = [enumerate_sites(p, (4.0, 6.0), 0.0)[2] for p in pH]
    coupled = [enumerate_sites(p, (4.0, 6.0), J)[2] for p in pH]
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.0), sharey=True)
    for k, ax in enumerate(axes):
        ax.plot(pH, [o[k] for o in ideal], "-", color=S.BLUE, label="independent site")
        ax.plot(pH, [o[k] for o in coupled], "--", color=S.VERMILION, label=fr"coupled sites, $J = {J:g}\,k_BT$")
        ax.set_xlabel("pH")
        ax.set_title(f"({'ab'[k]}) site {k + 1}, " + r"p$K_a$ = " + ("4" if k == 0 else "6"))
        ax.set_xlim(2, 8); ax.set_ylim(-0.02, 1.02)
    axes[0].set_ylabel("deprotonated fraction")
    axes[1].legend(loc="lower right")
    fig.tight_layout()
    S.save(fig, "fig_9_coupled_sites")


if __name__ == "__main__":
    self_test()
    print("Two sites, pKa = 4 and 6; J = 2 k_B T between deprotonated sites")
    print("pH   f1(HH)   f2(HH)   f1(J=2)  f2(J=2)")
    for pH in (2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0):
        ideal = (fraction_deprotonated(pH, 4.0), fraction_deprotonated(pH, 6.0))
        _, _, coupled = enumerate_sites(pH, (4.0, 6.0), J=2.0)
        print(f"{pH:3.1f}  {ideal[0]:7.4f}  {ideal[1]:7.4f}  {coupled[0]:7.4f}  {coupled[1]:7.4f}")
    plot()
