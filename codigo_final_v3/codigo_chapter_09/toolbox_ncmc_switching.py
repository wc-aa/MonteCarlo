"""Toolbox of Section 9.3.5: abrupt proposal versus staged NCMC.

Didactic model in units of k_B T. A site d = 0/1 is coupled to a slow
coordinate y through u(y, d) = k (y - a d)^2 / 2 - d ln(10) (pH - pKa).
The configurational integrals of both end states are equal, so the exact
fraction follows Henderson-Hasselbalch. The staged trajectory is a proposal
mechanism; it does not represent the physical kinetics of a proton.
"""

from __future__ import annotations

import math
import matplotlib.pyplot as plt
import mcbook_style as S
import random


LN10 = math.log(10.0)


def reduced_potential(y: float, lam: float, pH: float, pKa: float, k: float, a: float) -> float:
    """Reduced potential beta*U for an intermediate value of lambda."""
    return 0.5 * k * (y - a * lam) ** 2 - lam * LN10 * (pH - pKa)


def relax_y(y: float, lam: float, pH: float, pKa: float, k: float, a: float,
            step_size: float, rng: random.Random) -> float:
    """One reversible Metropolis step at fixed lambda."""
    trial = y + rng.uniform(-step_size, step_size)
    delta = reduced_potential(trial, lam, pH, pKa, k, a) - reduced_potential(y, lam, pH, pKa, k, a)
    if delta <= 0.0 or rng.random() < math.exp(-delta):
        return trial
    return y


def switching_proposal(y: float, old: int, pH: float, pKa: float, k: float, a: float,
                       n_switch: int, relax_per_stage: int, step_size: float,
                       rng: random.Random) -> tuple[float, float]:
    """Builds a candidate and returns (new y, reduced work)."""
    direction = 1 - 2 * old
    lam = float(old)
    work = 0.0
    for stage in range(1, n_switch + 1):
        new_lam = old + direction * stage / n_switch
        work += reduced_potential(y, new_lam, pH, pKa, k, a) - reduced_potential(y, lam, pH, pKa, k, a)
        lam = new_lam
        if stage < n_switch:
            for _ in range(relax_per_stage):
                y = relax_y(y, lam, pH, pKa, k, a, step_size, rng)
    return y, work


def simulate(n_switch: int, seed: int, attempts: int = 40_000, burn_in: int = 3_000,
             pH: float = 5.0, pKa: float = 5.0, k: float = 5.0, a: float = 1.5,
             relax_per_stage: int = 1, step_size: float = 0.8) -> tuple[float, float]:
    """Returns the deprotonated fraction and the acceptance of chemical changes."""
    rng = random.Random(seed)
    y = 0.0
    state = 0
    accepted = 0
    sampled = 0
    deprotonated = 0
    for attempt in range(attempts + burn_in):
        for _ in range(3):
            y = relax_y(y, float(state), pH, pKa, k, a, step_size, rng)
        candidate_y, work = switching_proposal(
            y, state, pH, pKa, k, a, n_switch, relax_per_stage, step_size, rng
        )
        if work <= 0.0 or rng.random() < math.exp(-work):
            y = candidate_y
            state = 1 - state
            if attempt >= burn_in:
                accepted += 1
        if attempt >= burn_in:
            sampled += 1
            deprotonated += state
    return deprotonated / sampled, accepted / sampled


def exact_fraction(pH: float, pKa: float) -> float:
    return 1.0 / (1.0 + 10.0 ** (pKa - pH))


def run_grid() -> list[tuple[int, float, float]]:
    results = []
    for index, n_switch in enumerate((1, 2, 4, 8, 16, 32)):
        fraction, acceptance = simulate(n_switch, seed=9300 + index)
        results.append((n_switch, fraction, acceptance))
    return results


def self_test() -> None:
    assert math.isclose(exact_fraction(5.0, 5.0), 0.5)
    for old in (0, 1):
        rng = random.Random(20 + old)
        _, work = switching_proposal(0.3, old, 5.0, 5.0, 5.0, 1.5, 1, 0, 0.8, rng)
        direct = reduced_potential(0.3, 1 - old, 5.0, 5.0, 5.0, 1.5)
        reverse = reduced_potential(0.3, old, 5.0, 5.0, 5.0, 1.5)
        assert math.isclose(work, direct - reverse, rel_tol=1e-14, abs_tol=1e-14)


def plot(results: list[tuple[int, float, float]]) -> None:
    """Figure 9.6: deprotonated fraction and chemical acceptance against the number of stages."""
    S.apply()
    stages = [r[0] for r in results]
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.axhline(0.5, color=S.GREY, ls="--", lw=1.6, label="exact value, 0.5")
    ax.plot(stages, [r[1] for r in results], "o-", color=S.BLUE, mec="black", mew=0.6, label=r"A$^-$ fraction")
    ax.plot(stages, [r[2] for r in results], "s-", color=S.VERMILION, mec="black", mew=0.6, label="chemical acceptance")
    ax.set_xscale("log", base=2)
    ax.set_xticks(stages); ax.set_xticklabels([str(s) for s in stages]); ax.minorticks_off()
    ax.set_ylim(0, 0.65)
    ax.set_xlabel("number of switching stages")
    ax.set_ylabel("fraction or probability")
    ax.legend(loc="lower right")
    fig.tight_layout()
    S.save(fig, "fig_9_ncmc_stages")


if __name__ == "__main__":
    self_test()
    grid = run_grid()
    print("pH = pKa = 5, k = 5, a = 1.5; 40000 attempts per protocol after 3000 discarded")
    print("stages  fraction_A-  acceptance")
    for steps, fraction, acceptance_rate in grid:
        print(f"{steps:6d}  {fraction:10.4f}  {acceptance_rate:10.4f}")
    plot(grid)
