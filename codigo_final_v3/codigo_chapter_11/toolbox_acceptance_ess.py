"""Toolbox of Section 11.7.2: a high acceptance does not guarantee a high effective sample size.

Two Metropolis chains sample the same bimodal distribution, an equal mixture of two unit Gaussians
centered at -4 and +4, which stands for two compositions separated by a free-energy barrier. The
first chain proposes local steps (Gaussian, standard deviation 0.45); the second mixes the same
local steps with jumps x -> -x + 0.7 g (probability 0.06) that connect the modes. Reported: the
acceptance, the number of mode crossings, the integrated autocorrelation time of the mode label
(Equation 11.62, truncated at the first nonpositive autocorrelation) and the effective sample size,
Equation (11.63). Draws Figure 11.16 (figures/fig_11_acceptance_ess).
"""
import math
import random
import numpy as np
import matplotlib.pyplot as plt
import mcbook_style as S

STEPS, BURN = 300_000, 10_000


def log_target(x):
    a, b = -0.5 * (x + 4.0) ** 2, -0.5 * (x - 4.0) ** 2
    m = max(a, b)
    return m + math.log(math.exp(a - m) + math.exp(b - m))


def autocorrelation(series):
    s = np.asarray(series, float) - np.mean(series)
    n = len(s)
    nfft = 1 << (2 * n - 1).bit_length()
    f = np.fft.rfft(s, nfft)
    c = np.fft.irfft(f * np.conj(f), nfft)[:n] / np.arange(n, 0, -1)
    return c / c[0]


def tau_int(rho, max_lag=20000):
    r = rho[1:max_lag]
    stop = np.flatnonzero(r <= 0.0)
    if stop.size:
        r = r[:stop[0]]
    return 1.0 + 2.0 * r.sum()


def run(p_global, seed):
    rng = random.Random(seed)
    x, acc, cross, prev = -4.0, 0, 0, -1
    xs, sign = [], []
    for step in range(STEPS + BURN):
        trial = -x + rng.gauss(0.0, 0.7) if rng.random() < p_global else x + rng.gauss(0.0, 0.45)
        lr = log_target(trial) - log_target(x)
        if lr >= 0.0 or math.log(1.0 - rng.random()) < lr:
            x = trial
            acc += step >= BURN
        if step >= BURN:
            sg = 1 if x >= 0 else -1
            cross += sg != prev
            prev = sg
            xs.append(x)
            sign.append(sg)
    return acc / STEPS, cross, np.array(xs), np.array(sign, float)


def main():
    out = {}
    print("chain                 acceptance   mode crossings   tau_int(mode)   ESS(mode)   <mode>")
    for name, pg, seed in (("local proposals", 0.0, 11707), ("local + global jumps", 0.06, 11708)):
        a, c, xs, sg = run(pg, seed)
        rho = autocorrelation(sg)
        t = tau_int(rho)
        out[name] = (xs, rho)
        print(f"{name:20s}  {a:10.4f}   {c:14d}   {t:13.1f}   {STEPS / t:9.1f}   {sg.mean():+.3f}")
    np.savez("toolbox_acceptance_ess.npz", x_local=out["local proposals"][0][:40000],
             x_mixed=out["local + global jumps"][0][:40000], r_local=out["local proposals"][1][:3000],
             r_mixed=out["local + global jumps"][1][:3000])
    plot()


def plot():
    d = np.load("toolbox_acceptance_ess.npz")
    S.apply()
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.0, 4.2), gridspec_kw=dict(width_ratios=[1.3, 1]))
    t = np.arange(len(d["x_local"]))
    a.plot(t, d["x_mixed"], color=S.VERMILION, lw=0.4, label="local + global jumps")
    a.plot(t, d["x_local"], color=S.BLUE, lw=0.7, label="local proposals")
    a.set_xlabel("step")
    a.set_ylabel("$x$")
    a.set_title("(a) trajectories")
    a.legend(loc="lower right", fontsize=9)
    lag = np.arange(len(d["r_local"]))
    b.plot(lag, d["r_local"], color=S.BLUE, lw=1.6, label="local proposals")
    b.plot(lag, d["r_mixed"], color=S.VERMILION, lw=1.6, label="local + global jumps")
    b.axhline(0, color=S.BLACK, lw=0.8)
    b.set_xlabel("lag $k$")
    b.set_ylabel(r"$\rho(k)$ of the mode label")
    b.set_title("(b) autocorrelation")
    b.legend(loc="upper right", fontsize=9)
    fig.tight_layout()
    S.save(fig, "fig_11_acceptance_ess")


if __name__ == "__main__":
    import sys
    plot() if sys.argv[1:] == ["plot"] else main()
