"""
Toolbox of Section 12.3.6: site-based GCMC of the Langmuir model against its exact statistics.

M = 24 independent sites; each attempt chooses a site uniformly and proposes to flip its
occupation, accepted with Equation (12.37), where eta = beta(mu + eps_s) and
beta Delta H = -eta Delta N. For nine values of eta between -5 and 5, two chains (started from
the empty and from the full lattice, 4000 sweeps, the first 500 discarded) are compared with the
exact coverage (12.32) and variance per site (12.35). At eta = 0 the complete distribution of N is
compared with the binomial (12.34). N is recorded after every attempt: at eta = 0 every flip is
accepted, N changes by +-1 at each attempt, and a record taken once per sweep of 24 attempts would
contain only even values of N (the chain is periodic with period 2); the script shows this.
Draws Figure 12.6 (figures/fig_12_langmuir).
Usage: python toolbox_langmuir_gcmc.py
"""
from math import comb, exp

import numpy as np
import matplotlib.pyplot as plt
import mcbook_style as S


def exact_statistics(eta, n_sites):
    theta = 1.0 / (1.0 + exp(-eta))
    return theta, n_sites * theta * (1.0 - theta)


def run_langmuir(eta, n_sites=24, sweeps=4000, burn=500, seed=1, full=False):
    rng = np.random.default_rng(seed)
    lattice = np.ones(n_sites, np.int8) if full else np.zeros(n_sites, np.int8)
    samples = []
    for sweep in range(sweeps):
        for _ in range(n_sites):
            i = rng.integers(n_sites)
            dn = 1 if lattice[i] == 0 else -1
            if rng.random() < min(1.0, exp(eta * dn)):
                lattice[i] = 1 - lattice[i]
            if sweep >= burn:                     # N recorded after every attempt (see the docstring)
                samples.append(int(lattice.sum()))
    v = np.asarray(samples, float)
    return v.mean() / n_sites, v.var(), v.astype(int)


def main():
    m = 24
    etas = np.linspace(-5.0, 5.0, 9)
    rows = []
    print("eta     theta exact  empty start  full start | Var(N)/M exact  MC")
    for j, eta in enumerate(etas):
        th, var = exact_statistics(float(eta), m)
        t0, v0, _ = run_langmuir(float(eta), m, seed=100 + j)
        t1, v1, _ = run_langmuir(float(eta), m, seed=900 + j, full=True)
        rows.append((eta, th, t0, t1, var / m, 0.5 * (v0 + v1) / m))
        print(f"{eta:+5.2f}   {th:.4f}       {t0:.4f}       {t1:.4f}     |  {var / m:.4f}         {0.5 * (v0 + v1) / m:.4f}")
    r = np.array(rows)
    print(f"Largest error: coverage {np.max(np.abs(0.5 * (r[:, 2] + r[:, 3]) - r[:, 1])):.4f}, "
          f"Var(N)/M {np.max(np.abs(r[:, 5] - r[:, 4])):.4f}; largest empty/full difference "
          f"{np.max(np.abs(r[:, 2] - r[:, 3])):.4f}")
    _, _, samples = run_langmuir(0.0, m, sweeps=40000, seed=4242)
    hist = np.bincount(samples, minlength=m + 1) / len(samples)
    binom = np.array([comb(m, n) for n in range(m + 1)]) / 2.0 ** m
    print(f"P(N) at eta = 0, 39 500 sweeps recorded after every attempt: largest |P_MC - P_binomial| = "
          f"{np.max(np.abs(hist - binom)):.4f}")
    per_sweep = samples[m - 1::m]
    print(f"Same chain recorded once per sweep: fraction of odd N = {np.mean(per_sweep % 2):.3f}; largest "
          f"|P - P_binomial| = {np.max(np.abs(np.bincount(per_sweep, minlength=m + 1) / len(per_sweep) - binom)):.4f}")

    S.apply()
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(14.0, 4.3))
    ee = np.linspace(-5.5, 5.5, 200)
    th = 1 / (1 + np.exp(-ee))
    a.plot(ee, th, color=S.BLACK, lw=1.8, label="exact, Eq. (12.32)")
    a.plot(r[:, 0], r[:, 2], "o", color=S.BLUE, mec="black", mew=0.5, label="empty start")
    a.plot(r[:, 0], r[:, 3], "s", mfc="none", mec=S.VERMILION, mew=1.6, label="full start")
    a.set_xlabel(r"$\beta(\mu + \epsilon_s)$"); a.set_ylabel(r"coverage $\theta$"); a.set_title("(a) isotherm")
    a.legend(loc="upper left", fontsize=10)
    b.plot(ee, th * (1 - th), color=S.BLACK, lw=1.8, label="exact, Eq. (12.35)")
    b.plot(r[:, 0], r[:, 5], "o", color=S.BLUE, mec="black", mew=0.5, label="GCMC")
    b.set_xlabel(r"$\beta(\mu + \epsilon_s)$"); b.set_ylabel(r"$\mathrm{Var}(N)/M$"); b.set_title("(b) fluctuations")
    b.legend(loc="upper left", fontsize=10)
    n = np.arange(m + 1)
    c.bar(n, binom, color=S.SKY, edgecolor=S.BLUE, lw=0.8, label="binomial, Eq. (12.34)")
    c.plot(n, hist, "o", color=S.VERMILION, mec="black", mew=0.5, label="GCMC, every attempt")
    c.plot(n, np.bincount(per_sweep, minlength=m + 1) / len(per_sweep), "D", mfc="none", mec=S.BLACK, mew=1.2, ms=6,
           label="GCMC, once per sweep")
    c.set_ylim(0, 0.42)
    c.set_xlabel(r"number of molecules $N$"); c.set_ylabel(r"$P(N)$"); c.set_title(r"(c) distribution at $\beta(\mu + \epsilon_s) = 0$")
    c.legend(loc="upper left", fontsize=10)
    fig.tight_layout()
    S.save(fig, "fig_12_langmuir")


if __name__ == "__main__":
    main()
