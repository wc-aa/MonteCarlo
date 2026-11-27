"""Toolbox of Section 11.1.6: the isomerization A <-> B in two state spaces.

Ideal limit (Delta U = 0) with N = 24 molecules. Two Metropolis chains that sample the same
equilibrium: (1) labeled particles, in which a randomly chosen molecule changes its identity
with acceptance min{1, exp(-beta Delta g)} and no combinatorial factor; (2) compositions, in
which N_B -> N_B +/- 1 is proposed directly and the acceptance carries the factor
(N - n)/(n + 1) of Equation (11.11). Both histograms of N_B are compared with the binomial
distribution of Equation (11.9). A third chain mixes the two prescriptions (labeled moves with
the combinatorial factor) and shows what happens when a factor is copied from one state space
into the other. Draws Figure 11.2 (figures/fig_11_isomerization).
"""
import math
import random
import numpy as np
import matplotlib.pyplot as plt
import mcbook_style as S

N = 24
CASES = (-1.0, 0.0, 1.2)
STEPS, BURN = 500_000, 20_000


def exact_distribution(n_total, bdg):
    w = np.array([math.comb(n_total, n) * math.exp(-bdg * n) for n in range(n_total + 1)])
    return w / w.sum()


def accept(rng, log_ratio):
    return log_ratio >= 0.0 or math.log(1.0 - rng.random()) < log_ratio     # 1 - u lies in (0, 1]


def labeled_chain(n_total, bdg, seed, extra_factor=False):
    """Labeled particles. extra_factor=True adds (N_A/(N_B+1)) by mistake (third chain)."""
    rng = random.Random(seed)
    ident = [False] * n_total            # False = A, True = B
    nb, hist = 0, np.zeros(n_total + 1)
    for step in range(STEPS + BURN):
        i = rng.randrange(n_total)
        if not ident[i]:                 # A -> B
            lr = -bdg + (math.log((n_total - nb) / (nb + 1)) if extra_factor else 0.0)
        else:                            # B -> A
            lr = bdg + (math.log(nb / (n_total - nb + 1)) if extra_factor else 0.0)
        if accept(rng, lr):
            ident[i] = not ident[i]
            nb += 1 if ident[i] else -1
        if step >= BURN:
            hist[nb] += 1
    return hist / hist.sum()


def composition_chain(n_total, bdg, seed):
    rng = random.Random(seed)
    nb, hist = 0, np.zeros(n_total + 1)
    for step in range(STEPS + BURN):
        if rng.random() < 0.5:
            if nb < n_total and accept(rng, math.log((n_total - nb) / (nb + 1)) - bdg):
                nb += 1
        elif nb > 0 and accept(rng, math.log(nb / (n_total - nb + 1)) + bdg):
            nb -= 1
        if step >= BURN:
            hist[nb] += 1
    return hist / hist.sum()


def self_test():
    p = exact_distribution(10, 0.7)
    pb = 1.0 / (1.0 + math.exp(0.7))
    assert abs(p.sum() - 1.0) < 1e-12 and abs(p @ np.arange(11) - 10 * pb) < 1e-12


def main():
    self_test()
    rows = []
    print(f"N = {N}; {STEPS} steps per chain after {BURN} of equilibration")
    print("beta*dg   <y_B> exact   labeled   composition   max|dP| labeled / composition")
    for k, bdg in enumerate(CASES):
        ex = exact_distribution(N, bdg)
        lab = labeled_chain(N, bdg, 1100 + k)
        com = composition_chain(N, bdg, 2100 + k)
        g = np.arange(N + 1) / N
        print(f"{bdg:+7.1f}   {g @ ex:11.4f}   {g @ lab:7.4f}   {g @ com:11.4f}   "
              f"{np.abs(lab - ex).max():.4f} / {np.abs(com - ex).max():.4f}")
        rows.append((bdg, ex, lab, com))
    wrong = labeled_chain(N, 0.0, 3100, extra_factor=True)
    ex0 = exact_distribution(N, 0.0)
    g = np.arange(N + 1) / N
    print(f"labeled moves with the factor N_A/(N_B+1) copied from the composition chain, beta*dg = 0: "
          f"<y_B> = {g @ wrong:.4f} (exact 0.5000), standard deviation of N_B {np.sqrt(wrong @ (np.arange(N + 1) - N * (g @ wrong)) ** 2):.3f} "
          f"(exact {np.sqrt(N * 0.25):.3f})")
    np.savez("toolbox_isomerization.npz", cases=np.array(CASES), ex=np.array([r[1] for r in rows]),
             lab=np.array([r[2] for r in rows]), com=np.array([r[3] for r in rows]), wrong=wrong)
    plot()


def plot():
    d = np.load("toolbox_isomerization.npz")
    S.apply()
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.0, 4.2), gridspec_kw=dict(width_ratios=[1.5, 1]))
    n = np.arange(N + 1)
    cols = (S.BLUE, S.GREEN, S.VERMILION)
    for k, bdg in enumerate(d["cases"]):
        a.plot(n, d["ex"][k], "-", color=cols[k], lw=1.6, label=r"exact, $\beta\Delta g^\circ = %+.1f$" % bdg)
        a.plot(n, d["lab"][k], "o", color=cols[k], mec="black", mew=0.4, ms=6)
        a.plot(n, d["com"][k], "s", mfc="none", mec=cols[k], mew=1.3, ms=8)
    a.plot([], [], "o", color="0.6", mec="black", mew=0.4, label="labeled particles")
    a.plot([], [], "s", mfc="none", mec="0.4", mew=1.3, label="compositions")
    a.set_xlabel(r"$N_B$")
    a.set_ylabel(r"$P(N_B)$")
    a.set_title(r"(a) $N = 24$")
    a.set_ylim(0, 0.27)
    a.legend(loc="upper center", ncol=2, fontsize=8.5)
    b.plot(n, exact_distribution(N, 0.0), "-", color=S.BLACK, lw=1.6, label="exact")
    b.plot(n, d["wrong"], "D", color=S.VERMILION, mec="black", mew=0.4, ms=6, label="labeled + copied factor")
    b.set_xlabel(r"$N_B$")
    b.set_ylabel(r"$P(N_B)$")
    b.set_title(r"(b) a factor copied across state spaces")
    b.legend(loc="upper left", fontsize=9)
    fig.tight_layout()
    S.save(fig, "fig_11_isomerization")


if __name__ == "__main__":
    import sys
    plot() if sys.argv[1:] == ["plot"] else main()
