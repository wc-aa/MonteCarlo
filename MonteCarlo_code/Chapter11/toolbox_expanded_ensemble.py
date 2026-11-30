"""Toolbox of Section 11.4.5: bias and reweighting in a discrete expanded ensemble.

A statistical model of the coupling coordinate of Rx/CFC, not a molecular simulator. The
coordinate lambda takes 31 values between 0 (decoupled) and 1 (coupled); the physical log weight
has a barrier of height 8 between the end states and a tilt of 1.2 in favor of lambda = 1:
ln pi(lambda) = -32 lambda (1 - lambda) + 1.2 lambda. Steps of +/-1 bin. One chain samples pi
directly; the other samples pi exp[W(lambda)] with W = +32 lambda (1 - lambda), which removes the
barrier, and recovers physical averages with Equation (11.51). Compared: end-state probability,
mean lambda, round trips between the end states, and the histograms. Draws Figure 11.8
(figures/fig_11_expanded_ensemble).
"""
import math
import random
import numpy as np
import matplotlib.pyplot as plt
import mcbook_style as S

NB, BARRIER, TILT = 31, 8.0, 1.2
STEPS, BURN = 1_200_000, 20_000
TRACE = 60_000


def lam(i):
    return i / (NB - 1)


def log_pi(i):
    x = lam(i)
    return -4.0 * BARRIER * x * (1.0 - x) + TILT * x


def W(i):
    x = lam(i)
    return 4.0 * BARRIER * x * (1.0 - x)


def run(biased, seed):
    rng = random.Random(seed)
    i, counts, trips, last = 0, np.zeros(NB), 0, 0
    trace = []
    for step in range(STEPS + BURN):
        j = i + (1 if rng.random() < 0.5 else -1)
        if 0 <= j < NB:
            lr = log_pi(j) - log_pi(i) + ((W(j) - W(i)) if biased else 0.0)
            if lr >= 0.0 or math.log(1.0 - rng.random()) < lr:
                i = j
        if step >= BURN:
            counts[i] += 1
            if len(trace) < TRACE:
                trace.append(lam(i))
            if i in (0, NB - 1) and i != last:
                trips += 1
                last = i
    return counts, trips, np.array(trace)


def physical(counts, reweight):
    w = counts * (np.exp(-np.array([W(i) for i in range(NB)])) if reweight else 1.0)
    return w / w.sum()


def main():
    plain, tp, trp = run(False, 11404)
    biased, tb, trb = run(True, 11405)
    ex = np.exp([log_pi(i) for i in range(NB)])
    ex /= ex.sum()
    lam_ = np.array([lam(i) for i in range(NB)])
    p_plain, p_rw, p_raw = physical(plain, False), physical(biased, True), physical(biased, False)
    end = lambda p: p[-1] / (p[0] + p[-1])
    print(f"exact probability of lambda = 1 among the end states: {end(ex):.4f}")
    print(f"  direct sampling {end(p_plain):.4f}; biased and reweighted {end(p_rw):.4f}; biased, not reweighted {end(p_raw):.4f}")
    print(f"exact mean lambda {lam_ @ ex:.4f}; direct {lam_ @ p_plain:.4f}; reweighted {lam_ @ p_rw:.4f}; not reweighted {lam_ @ p_raw:.4f}")
    print(f"passages between the end states in {STEPS} steps: direct {tp}, biased {tb}")
    print(f"largest |P - P_exact|: direct {np.abs(p_plain - ex).max():.4f}, biased and reweighted {np.abs(p_rw - ex).max():.4f}")
    np.savez("toolbox_expanded_ensemble.npz", ex=ex, p_plain=p_plain, p_rw=p_rw, p_raw=p_raw, trp=trp, trb=trb)
    plot()


def plot():
    d = np.load("toolbox_expanded_ensemble.npz")
    S.apply()
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.0, 4.2), gridspec_kw=dict(width_ratios=[1.3, 1]))
    t = np.arange(len(d["trp"]))
    a.plot(t, d["trb"], color=S.VERMILION, lw=0.6, label="biased")
    a.plot(t, d["trp"], color=S.BLUE, lw=0.9, label="direct")
    a.set_xlabel("step")
    a.set_ylabel(r"$\lambda$")
    a.set_title("(a) trajectories")
    a.legend(loc="center right", fontsize=9)
    lam_ = np.linspace(0, 1, NB)
    b.plot(lam_, d["ex"], "-", color=S.BLACK, lw=1.6, label="exact physical")
    b.plot(lam_, d["p_rw"], "o", color=S.VERMILION, mec="black", mew=0.4, ms=6, label="biased, reweighted")
    b.plot(lam_, d["p_raw"], "s", mfc="none", mec=S.VERMILION, mew=1.2, ms=6, label="biased, not reweighted")
    b.plot(lam_, d["p_plain"], "^", color=S.BLUE, mec="black", mew=0.4, ms=6, label="direct")
    b.set_yscale("log")
    b.set_xlabel(r"$\lambda$")
    b.set_ylabel(r"$P(\lambda)$")
    b.set_title("(b) distributions")
    b.legend(loc="lower center", fontsize=8.5)
    fig.tight_layout()
    S.save(fig, "fig_11_expanded_ensemble")


if __name__ == "__main__":
    import sys
    plot() if sys.argv[1:] == ["plot"] else main()
