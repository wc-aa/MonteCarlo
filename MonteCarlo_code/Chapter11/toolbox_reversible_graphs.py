"""Toolbox of Section 11.5.7: reversible bonds on a small enumerable graph.

Six vertices, maximum valence 2, 15 possible edges, weight pi(G) proportional to z^m(G) with
z = 1.7 and m the number of bonds. All 2^15 edge subsets are enumerated to obtain the exact
distributions of m and of the size of the largest cluster. Three chains:
  (1) toggle a uniformly chosen edge among all 15 (symmetric proposal);
  (2) choose formation or breaking with probability 1/2, then a uniformly chosen formable pair
      (M_f candidates) or existing bond (M_b candidates), with the proposal ratio of
      Equation (11.58);
  (3) the same proposal as (2) without the ratio M_f/M_b', as if the proposal were symmetric.
Draws Figure 11.14 (figures/fig_11_reversible_graphs).
"""
import itertools
import math
import random
from collections import Counter
import numpy as np
import matplotlib.pyplot as plt
import mcbook_style as S

N, VAL, Z = 6, 2, 1.7
EDGES = tuple(itertools.combinations(range(N), 2))
STEPS, BURN = 600_000, 20_000


def degrees(mask):
    d = [0] * N
    for k, (i, j) in enumerate(EDGES):
        if mask >> k & 1:
            d[i] += 1
            d[j] += 1
    return d


def valid(mask):
    return max(degrees(mask)) <= VAL


def largest_cluster(mask):
    parent = list(range(N))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for k, (i, j) in enumerate(EDGES):
        if mask >> k & 1:
            parent[find(i)] = find(j)
    return max(Counter(find(i) for i in range(N)).values())


def formable(mask):
    d = degrees(mask)
    return [k for k, (i, j) in enumerate(EDGES) if not mask >> k & 1 and d[i] < VAL and d[j] < VAL]


def breakable(mask):
    return [k for k in range(len(EDGES)) if mask >> k & 1]


def exact():
    pm, pc, tot = Counter(), Counter(), 0.0
    for mask in range(1 << len(EDGES)):
        if valid(mask):
            w = Z ** bin(mask).count("1")
            tot += w
            pm[bin(mask).count("1")] += w
            pc[largest_cluster(mask)] += w
    return {k: v / tot for k, v in pm.items()}, {k: v / tot for k, v in pc.items()}, sum(1 for m in range(1 << len(EDGES)) if valid(m))


def accept(rng, lr):
    return lr >= 0.0 or math.log(1.0 - rng.random()) < lr


def chain(kind, seed):
    rng = random.Random(seed)
    mask, pm, pc = 0, Counter(), Counter()
    for step in range(STEPS + BURN):
        if kind == "toggle":
            trial = mask ^ (1 << rng.randrange(len(EDGES)))
            if valid(trial):
                dm = bin(trial).count("1") - bin(mask).count("1")
                if accept(rng, dm * math.log(Z)):
                    mask = trial
        else:
            if rng.random() < 0.5:                     # formation
                f = formable(mask)
                if f:
                    trial = mask | (1 << rng.choice(f))
                    lr = math.log(Z) + (math.log(len(f) / len(breakable(trial))) if kind == "pairs" else 0.0)
                    if accept(rng, lr):
                        mask = trial
            else:                                      # breaking
                b = breakable(mask)
                if b:
                    trial = mask & ~(1 << rng.choice(b))
                    lr = -math.log(Z) + (math.log(len(b) / len(formable(trial))) if kind == "pairs" else 0.0)
                    if accept(rng, lr):
                        mask = trial
        if step >= BURN:
            pm[bin(mask).count("1")] += 1
            pc[largest_cluster(mask)] += 1
    n = sum(pm.values())
    return {k: v / n for k, v in pm.items()}, {k: v / n for k, v in pc.items()}


def err(a, b):
    return max(abs(a.get(k, 0) - b.get(k, 0)) for k in set(a) | set(b))


def main():
    em, ec, nvalid = exact()
    print(f"N = {N}, maximum valence {VAL}, z = {Z}: {nvalid} valid graphs out of {1 << len(EDGES)} edge subsets")
    res = {}
    for k, kind in enumerate(("toggle", "pairs", "naive")):
        res[kind] = chain(kind, 11505 + k)
    mean = lambda p: sum(k * v for k, v in p.items())
    print(f"mean number of bonds: exact {mean(em):.4f}; toggle {mean(res['toggle'][0]):.4f}; "
          f"pairs with M_f/M_b' {mean(res['pairs'][0]):.4f}; pairs without the ratio {mean(res['naive'][0]):.4f}")
    print(f"largest |dP| (bonds / largest cluster): toggle {err(em, res['toggle'][0]):.4f} / {err(ec, res['toggle'][1]):.4f}; "
          f"pairs {err(em, res['pairs'][0]):.4f} / {err(ec, res['pairs'][1]):.4f}; "
          f"without the ratio {err(em, res['naive'][0]):.4f} / {err(ec, res['naive'][1]):.4f}")
    ks = range(0, N + 1)
    np.savez("toolbox_reversible_graphs.npz", m=np.array(list(ks)),
             em=[em.get(k, 0) for k in ks], ec=[ec.get(k, 0) for k in ks],
             tm=[res["toggle"][0].get(k, 0) for k in ks], tc=[res["toggle"][1].get(k, 0) for k in ks],
             pm=[res["pairs"][0].get(k, 0) for k in ks], pc=[res["pairs"][1].get(k, 0) for k in ks],
             nm=[res["naive"][0].get(k, 0) for k in ks], nc=[res["naive"][1].get(k, 0) for k in ks])
    plot()


def plot():
    d = np.load("toolbox_reversible_graphs.npz")
    S.apply()
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2))
    for ax, key, xl, ttl in ((axes[0], "m", "number of bonds $m$", "(a) bonds"),
                              (axes[1], "c", "size of the largest cluster", "(b) largest cluster")):
        x = d["m"]
        ax.bar(x, d["e" + key], width=0.75, color=S.SKY, edgecolor=S.BLUE, label="exact enumeration")
        ax.plot(x, d["t" + key], "o", color=S.BLUE, mec="black", mew=0.5, ms=7, label="edge toggle")
        ax.plot(x, d["p" + key], "s", mfc="none", mec=S.GREEN, mew=1.4, ms=9, label=r"pairs, with $M_f/M_b'$")
        ax.plot(x, d["n" + key], "D", color=S.VERMILION, mec="black", mew=0.5, ms=6, label="pairs, without the ratio")
        ax.set_xlabel(xl)
        ax.set_ylabel("probability")
        ax.set_title(ttl)
    axes[0].legend(loc="upper left", fontsize=9)
    axes[1].set_xlim(0.4, 6.6)
    fig.tight_layout()
    S.save(fig, "fig_11_reversible_graphs")


if __name__ == "__main__":
    import sys
    plot() if sys.argv[1:] == ["plot"] else main()
