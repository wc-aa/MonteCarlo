"""Toolbox of Section 11.2.9: the reactive weight in logarithms and validation by enumeration.

Ideal reaction A + B <-> C + D (Delta nu = 0) with initial populations (18, 12, 3, 5) and K = 4.
The extent xi is changed by +/-1 with equal probability (symmetric proposal). The log of the
thermodynamic ratio, Equation (11.32), is evaluated with lgamma; the chain is compared with the
exact distribution obtained by enumerating every allowed extent. Two checks of Section 11.2.8:
algebraic reversibility, ln R(o -> n) = -ln R(n -> o), and the histogram. A second chain omits
the factorial term of Equation (11.24), which Section 11.2.3 shows is not optional. Draws Figure 11.4 (figures/fig_11_reactive_weight).
"""
import math
import random
import numpy as np
import matplotlib.pyplot as plt
import mcbook_style as S

NU = (-1, -1, +1, +1)
N0 = (18, 12, 3, 5)
LOG_K = math.log(4.0)
STEPS, BURN = 500_000, 20_000


def pops(x):
    return tuple(n + x * v for n, v in zip(N0, NU))


def valid(x):
    return min(pops(x)) >= 0


def extents():
    lo, hi = 0, 0
    while valid(lo - 1):
        lo -= 1
    while valid(hi + 1):
        hi += 1
    return list(range(lo, hi + 1))


def log_ratio(x, d):
    """ln R_thermo for the move x -> x + d, Equation (11.32) with Delta nu = 0 and Delta U = 0."""
    n = pops(x)
    return d * LOG_K + sum(math.lgamma(ni + 1) - math.lgamma(ni + d * v + 1) for ni, v in zip(n, NU))


def log_ratio_no_factorials(x, d):
    """The same move without the factorial (indistinguishability) term: only K^xi."""
    return d * LOG_K


def exact():
    xs = extents()
    lw = np.array([x * LOG_K - sum(math.lgamma(n + 1) for n in pops(x)) for x in xs])
    w = np.exp(lw - lw.max())
    return np.array(xs), w / w.sum()


def chain(ratio, seed):
    rng = random.Random(seed)
    xs = extents()
    x, hist = 0, np.zeros(len(xs))
    for step in range(STEPS + BURN):
        d = 1 if rng.random() < 0.5 else -1
        if valid(x + d):
            lr = ratio(x, d)
            if lr >= 0.0 or math.log(1.0 - rng.random()) < lr:
                x += d
        if step >= BURN:
            hist[x - xs[0]] += 1
    return hist / hist.sum()


def main():
    xs, p = exact()
    rev = max(abs(log_ratio(x, 1) + log_ratio(x + 1, -1)) for x in xs[:-1])
    assert rev < 1e-12
    mc = chain(log_ratio, 11202)
    bad = chain(log_ratio_no_factorials, 11203)
    print("Reaction A + B <-> C + D, N0 = (18, 12, 3, 5), K = 4")
    print(f"allowed extents: {xs[0]} ... {xs[-1]}")
    print(f"largest |ln R(x -> x+1) + ln R(x+1 -> x)|: {rev:.1e}")
    print(f"mean extent: exact {xs @ p:.4f}, Monte Carlo {xs @ mc:.4f}, without factorials {xs @ bad:.4f}")
    print(f"largest |P_MC - P_exact|: {np.abs(mc - p).max():.4f}; without factorials: {np.abs(bad - p).max():.4f}")
    np.savez("toolbox_reactive_weight.npz", xs=xs, p=p, mc=mc, bad=bad)
    plot()


def plot():
    d = np.load("toolbox_reactive_weight.npz")
    S.apply()
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    ax.bar(d["xs"], d["p"], width=0.75, color=S.SKY, edgecolor=S.BLUE, label="exact enumeration")
    ax.plot(d["xs"], d["mc"], "o", color=S.BLUE, mec="black", mew=0.5, ms=7, label="Monte Carlo, Equation (11.32)")
    ax.plot(d["xs"], d["bad"], "D", color=S.VERMILION, mec="black", mew=0.5, ms=6,
            label=r"without factorials ($K^{\xi}$ only)")
    ax.set_xlabel(r"extent of reaction $\xi$")
    ax.set_ylabel(r"$P(\xi)$")
    ax.legend(loc="upper left", fontsize=9)
    fig.tight_layout()
    S.save(fig, "fig_11_reactive_weight")


if __name__ == "__main__":
    import sys
    plot() if sys.argv[1:] == ["plot"] else main()
