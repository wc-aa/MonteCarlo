"""
Reference Laboratory — Pivot versus reptation for the self-avoiding walk on the square lattice
==============================================================================================
Chapter 7, Monte Carlo Simulations Applied to the Study of Polymers.

Two Markov-chain algorithms for n-step SAWs on the square lattice:
  * pivot: choose a site k uniformly among 1..n-1 and one of the 7 non-identity symmetry
    operations of the square lattice (rotations by 90, 180, 270 degrees and 4 reflections);
    apply it to the part of the walk after k, using site k as origin; accept if the result is
    self-avoiding;
  * reptation (slithering snake): choose an end with probability 1/2 and one of the 3
    non-reversing directions with probability 1/3; append a step at that end and delete one
    at the other end; accept if self-avoiding (the site vacated by the other end is free).
Both proposals are symmetric and every self-avoiding result is accepted, so both sample the
uniform distribution over n-step SAWs (reptation only within the ergodic class of the
straight rod, which is the whole space for the n used here).
The laboratory compares:
  1. <R^2> for n = 8 and 12 with exact enumeration;
  2. the integrated autocorrelation time of R^2, in attempted moves, for n = 25-200;
  3. the exponent nu from pivot runs up to n = 800, against the exact two-dimensional value 3/4.
Usage:  python rl_pivot_vs_reptation.py          (about 2 min)
"""
import time
from collections import deque
import numpy as np
from common_plot import plt, save, log_ticks

OPS = np.array([[[0, -1], [1, 0]], [[-1, 0], [0, -1]], [[0, 1], [-1, 0]],      # rotations
                [[1, 0], [0, -1]], [[-1, 0], [0, 1]], [[0, 1], [1, 0]], [[0, -1], [-1, 0]]])  # reflections
DIRS = ((1, 0), (-1, 0), (0, 1), (0, -1))
KEY = 1 << 21


def enumerate_R2(n_max):
    c = np.zeros(n_max + 1, dtype=np.int64); s = np.zeros(n_max + 1, dtype=np.int64)
    vis = {(0, 0)}
    def grow(x, y, n):
        for dx, dy in DIRS:
            p = (x + dx, y + dy)
            if p in vis:
                continue
            c[n + 1] += 1; s[n + 1] += p[0] ** 2 + p[1] ** 2
            if n + 1 < n_max:
                vis.add(p); grow(p[0], p[1], n + 1); vis.remove(p)
    grow(0, 0, 0)
    return s / np.maximum(c, 1)


def keys(xy):
    return xy[:, 0] * KEY + xy[:, 1]


def pivot_run(n, n_att, rng, sample_every=1):
    walk = np.column_stack([np.arange(n + 1), np.zeros(n + 1, dtype=np.int64)])
    R2 = np.empty(n_att // sample_every); acc = 0
    ks = rng.integers(1, n, n_att); gs = rng.integers(0, 7, n_att)
    for t in range(n_att):
        k = ks[t]
        moved = (walk[k + 1:] - walk[k]) @ OPS[gs[t]].T + walk[k]
        if not np.isin(keys(moved), keys(walk[:k + 1])).any():
            walk[k + 1:] = moved; acc += 1
        if t % sample_every == 0:
            d = walk[-1] - walk[0]; R2[t // sample_every] = d @ d
    return R2, acc / n_att


def reptation_run(n, n_att, rng, sample_every=1):
    sites = deque((i, 0) for i in range(n + 1)); occ = set(sites)
    R2 = np.empty(n_att // sample_every); acc = 0
    ends = rng.integers(0, 2, n_att); dsel = rng.integers(0, 3, n_att)
    for t in range(n_att):
        if ends[t] == 0:                       # grow at the head (right end), drop the tail
            h, h2, tail = sites[-1], sites[-2], sites[0]
        else:
            h, h2, tail = sites[0], sites[1], sites[-1]
        back = (h2[0] - h[0], h2[1] - h[1])
        opts = [d for d in DIRS if d != back]
        d = opts[dsel[t]]
        new = (h[0] + d[0], h[1] + d[1])
        if new not in occ or new == tail:
            occ.discard(tail)
            if ends[t] == 0:
                sites.popleft(); sites.append(new)
            else:
                sites.pop(); sites.appendleft(new)
            occ.add(new); acc += 1
        if t % sample_every == 0:
            a, b = sites[0], sites[-1]
            R2[t // sample_every] = (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2
    return R2, acc / n_att


def tau_int(x, c=6.0):
    x = x - x.mean(); n = len(x)
    f = np.fft.rfft(x, 2 * n)
    acf = np.fft.irfft(f * np.conj(f))[:n] / (np.arange(n, 0, -1) * x.var())
    tau = 0.5
    for M in range(1, n):
        tau += acf[M]
        if M >= c * tau:
            break
    return tau


def mean_err(x, tau):
    return x.mean(), x.std(ddof=1) * np.sqrt(2 * tau / len(x))


def main(seed=2026):
    rng = np.random.default_rng(seed)
    exact = enumerate_R2(12)
    print("Part 1. <R^2> against exact enumeration")
    print(f"{'n':>3} {'exact':>8} {'pivot':>16} {'reptation':>16}")
    part1 = {}
    for n in (8, 12):
        Rp, _ = pivot_run(n, 400_000, rng); Rp = Rp[20_000:]
        Rr, _ = reptation_run(n, 400_000, rng); Rr = Rr[20_000:]
        mp, ep = mean_err(Rp, tau_int(Rp)); mr, er = mean_err(Rr, tau_int(Rr))
        part1[n] = (exact[n], mp, ep, mr, er)
        print(f"{n:>3} {exact[n]:>8.4f} {mp:>9.4f} +- {ep:<6.4f} {mr:>9.4f} +- {er:<6.4f}")

    print("\nPart 2. Integrated autocorrelation time of R^2 (attempted moves) and CPU cost")
    print(f"{'n':>4} {'acc piv':>8} {'tau piv':>9} {'acc rep':>8} {'tau rep':>10} {'us/att piv':>11} {'us/att rep':>11}")
    ns2 = [25, 50, 100, 200]; tp, tr, cp, cr = [], [], [], []
    for n in ns2:
        t0 = time.process_time(); Rp, ap = pivot_run(n, 60_000, rng); t1 = time.process_time()
        se = max(1, n // 10)
        Rr, ar = reptation_run(n, 400 * n * n // 4, rng, sample_every=se); t2 = time.process_time()
        tau_p = tau_int(Rp[2000:]); tau_r = tau_int(Rr[len(Rr) // 10:]) * se
        tp.append(tau_p); tr.append(tau_r)
        cp.append(1e6 * (t1 - t0) / 60_000); cr.append(1e6 * (t2 - t1) / (400 * n * n // 4))
        print(f"{n:>4} {ap:>8.3f} {tau_p:>9.1f} {ar:>8.3f} {tau_r:>10.0f} {cp[-1]:>11.1f} {cr[-1]:>11.2f}")
    zp = np.polyfit(np.log(ns2), np.log(tp), 1)[0]; zr = np.polyfit(np.log(ns2), np.log(tr), 1)[0]
    print(f"tau ~ n^z:  z = {zp:.2f} (pivot),  z = {zr:.2f} (reptation)")

    print("\nPart 3. Flory exponent from the pivot algorithm")
    ns3 = [25, 50, 100, 200, 400, 800]; R2m, R2e = [], []
    for n in ns3:
        Rp, _ = pivot_run(n, 200_000, rng); Rp = Rp[10_000:]
        m, e = mean_err(Rp, tau_int(Rp)); R2m.append(m); R2e.append(e)
        print(f"n = {n:>4}: <R^2> = {m:10.2f} +- {e:.2f}")
    R2m, R2e = np.array(R2m), np.array(R2e)
    loc = [np.log(R2m[i + 1] / R2m[i]) / np.log(ns3[i + 1] / ns3[i]) for i in range(len(ns3) - 1)]
    sl = np.polyfit(np.log(ns3[2:]), np.log(R2m[2:]), 1, w=R2m[2:] / R2e[2:])[0]
    print("local slopes 2nu(n):", " ".join(f"{v:.3f}" for v in loc))
    print(f"fit n = 100-800:  2nu = {sl:.3f}  ->  nu = {sl/2:.3f}   (exact 3/4)")

    fig, ax = plt.subplots(1, 3, figsize=(9.8, 3.3))
    for j, n in enumerate((8, 12)):
        ex, mp, ep, mr, er = part1[n]
        ax[0].errorbar([j - 0.1], [mp / ex], [ep / ex], fmt="o", ms=5, capsize=2, color="C0", label="pivot" if j == 0 else None)
        ax[0].errorbar([j + 0.1], [mr / ex], [er / ex], fmt="s", ms=5, capsize=2, color="C3", label="reptation" if j == 0 else None)
    ax[0].axhline(1, color="k", ls="--", lw=0.8)
    ax[0].set_xticks([0, 1]); ax[0].set_xticklabels(["$n=8$", "$n=12$"]); ax[0].set_xlim(-0.6, 1.6)
    ax[0].set_ylabel(r"$\langle R^2\rangle$ / exact"); ax[0].legend(frameon=False)
    ax[0].set_title("(a) same equilibrium measure", loc="left")
    ax[1].loglog(ns2, tp, "o-", ms=4, label=f"pivot, slope {zp:.2f}")
    ax[1].loglog(ns2, tr, "s-", ms=4, color="C3", label=f"reptation, slope {zr:.2f}")
    ax[1].set_xlabel("number of steps $n$"); ax[1].set_ylabel(r"$\tau_{int}(R^2)$ (attempted moves)")
    ax[1].legend(frameon=False); ax[1].set_title("(b) autocorrelation time", loc="left"); log_ticks(ax[1], ns2)
    ax[2].errorbar(ns3, R2m / np.array(ns3) ** 1.5, R2e / np.array(ns3) ** 1.5, fmt="o-", ms=4, capsize=2)
    ax[2].set_xscale("log"); ax[2].set_xlabel("number of steps $n$")
    ax[2].set_ylabel(r"$\langle R^2\rangle / n^{3/2}$")
    ax[2].set_title(r"(c) approach to $\nu=3/4$", loc="left"); log_ticks(ax[2], ns3)
    fig.tight_layout(); save(fig, "rl_pivot_vs_reptation")


if __name__ == "__main__":
    main()
