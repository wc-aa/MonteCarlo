"""Toolbox of Section 11.3.8: exact dimerization 2A <-> A2 in the variable inventory.

Ideal limit; K° = 12 and the box size enters only through the dimensionless product V c°.
Initial populations N_A = 30 and N_A2 = 2 (34 monomer units). (a) The extent of reaction is
changed by +/-1 with equal probability and accepted with Equation (11.39) (forward) or (11.40)
(reverse), evaluated with lgamma; the histogram is compared with the exact enumeration of
Equation (11.44), and the forward and reverse ratios of each pair of states are checked to be
inverse. (b) The dimer fraction 2<N_A2>/34 against V c° (dilution): exact curve, Monte Carlo
points, and the result of omitting the volume factor (V c°)^(Delta nu), which makes the
composition independent of the dilution. Draws Figure 11.6 (figures/fig_11_dimerization).
"""
import math
import random
import numpy as np
import matplotlib.pyplot as plt
import mcbook_style as S

NA0, ND0, K0 = 30, 2, 12.0
STEPS, BURN = 400_000, 20_000
VC_BASE = 40.0
VC_SCAN = (5.0, 20.0, 80.0, 320.0)


def pops(x):
    return NA0 - 2 * x, ND0 + x


def extents():
    return list(range(-ND0, NA0 // 2 + 1))


def log_weight(x, vc, volume_factor=True):
    na, nd = pops(x)
    return x * (math.log(K0) - (math.log(vc) if volume_factor else 0.0)) - math.lgamma(na + 1) - math.lgamma(nd + 1)


def exact(vc, volume_factor=True):
    xs = np.array(extents())
    lw = np.array([log_weight(x, vc, volume_factor) for x in xs])
    w = np.exp(lw - lw.max())
    return xs, w / w.sum()


def log_ratio(x, d, vc, volume_factor=True):
    """Forward (d = +1), Equation (11.39), or reverse (d = -1), Equation (11.40), with Delta U = 0."""
    na, nd = pops(x)
    lk = math.log(K0) - (math.log(vc) if volume_factor else 0.0)
    if d == +1:
        return lk + math.log(na * (na - 1)) - math.log(nd + 1)
    return -lk + math.log(nd) - math.log((na + 1) * (na + 2))


def chain(vc, seed, volume_factor=True):
    rng = random.Random(seed)
    xs = extents()
    x, hist = 0, np.zeros(len(xs))
    for step in range(STEPS + BURN):
        d = 1 if rng.random() < 0.5 else -1
        na, nd = pops(x + d)
        if na >= 0 and nd >= 0:
            lr = log_ratio(x, d, vc, volume_factor)
            if lr >= 0.0 or math.log(1.0 - rng.random()) < lr:
                x += d
        if step >= BURN:
            hist[x - xs[0]] += 1
    return hist / hist.sum()


def main():
    xs = np.array(extents())
    rev = max(abs(log_ratio(x, 1, VC_BASE) + log_ratio(x + 1, -1, VC_BASE)) for x in xs[:-1])
    lw = max(abs(log_ratio(x, 1, VC_BASE) - (log_weight(x + 1, VC_BASE) - log_weight(x, VC_BASE))) for x in xs[:-1])
    assert rev < 1e-12 and lw < 1e-12
    _, p = exact(VC_BASE)
    mc = chain(VC_BASE, 11303)
    print(f"2A <-> A2, K° = {K0}, V c° = {VC_BASE}, N_A(0) = {NA0}, N_A2(0) = {ND0}")
    print(f"largest |ln R+ (x) + ln R- (x+1)|: {rev:.1e}; Equations (11.39)-(11.40) against Equation (11.44): {lw:.1e}")
    print(f"mean extent: exact {xs @ p:.4f}, Monte Carlo {xs @ mc:.4f}; largest |dP| {np.abs(mc - p).max():.4f}")
    print("dilution scan: V c°   dimer fraction exact   Monte Carlo   volume factor omitted")
    scan = []
    for k, vc in enumerate(VC_SCAN):
        _, pe = exact(vc)
        pm = chain(vc, 11310 + k)
        fe = 2 * (ND0 + xs @ pe) / (NA0 + 2 * ND0)
        fm = 2 * (ND0 + xs @ pm) / (NA0 + 2 * ND0)
        _, pw = exact(vc, volume_factor=False)
        fw = 2 * (ND0 + xs @ pw) / (NA0 + 2 * ND0)
        print(f"              {vc:6.0f}   {fe:20.4f}   {fm:11.4f}   {fw:21.4f}")
        scan.append((vc, fe, fm, fw))
    np.savez("toolbox_dimerization.npz", xs=xs, p=p, mc=mc, scan=np.array(scan))
    plot()


def plot():
    d = np.load("toolbox_dimerization.npz")
    S.apply()
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.0, 4.2))
    a.bar(d["xs"], d["p"], width=0.75, color=S.SKY, edgecolor=S.BLUE, label="exact enumeration")
    a.plot(d["xs"], d["mc"], "o", color=S.BLUE, mec="black", mew=0.5, ms=7, label="Monte Carlo")
    a.set_xlabel(r"extent of reaction $\xi$")
    a.set_ylabel(r"$P(\xi)$")
    a.set_title(r"(a) $V c^\circ = 40$")
    a.legend(loc="upper left", fontsize=9)
    vc = np.logspace(np.log10(3), np.log10(500), 60)
    xs = d["xs"]
    frac = [2 * (ND0 + xs @ exact(v)[1]) / (NA0 + 2 * ND0) for v in vc]
    fw = 2 * (ND0 + xs @ exact(40.0, False)[1]) / (NA0 + 2 * ND0)
    s = d["scan"]
    b.semilogx(vc, frac, "-", color=S.BLUE, lw=1.8, label="exact")
    b.semilogx(s[:, 0], s[:, 2], "o", color=S.BLUE, mec="black", mew=0.5, ms=7, label="Monte Carlo")
    b.axhline(fw, ls="--", color=S.VERMILION, lw=1.6, label=r"volume factor omitted")
    b.set_xlabel(r"$V c^\circ$")
    b.set_ylabel("dimer fraction")
    b.set_title("(b) dilution")
    b.set_ylim(0, 1.05)
    b.legend(loc="lower left", fontsize=9)
    fig.tight_layout()
    S.save(fig, "fig_11_dimerization")


if __name__ == "__main__":
    import sys
    plot() if sys.argv[1:] == ["plot"] else main()
