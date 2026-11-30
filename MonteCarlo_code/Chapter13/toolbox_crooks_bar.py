"""
Toolbox of Section 13.2.8: Crooks and BAR for a change of stiffness.

A particle in the potential 0.5 k x^2 whose stiffness changes linearly from k0 = 1 to k1 = 4 in 20
perturbation steps (forward) or from 4 to 1 (reverse), each followed by one Metropolis move at the
new stiffness, so that the propagation preserves the instantaneous Boltzmann distribution. The
protocol is fast on purpose, so that the work distributions are broad. Each of the 4000 forward and
4000 reverse trajectories starts from its own equilibrium (300
Metropolis moves). Delta F = (k_B T/2) ln(k1/k0), Equation (13.12). The script compares the exact
value with the forward and reverse Jarzynski estimates and with BAR (13.27), and fits the slope of
Equation (13.11) on the bins where both histograms have at least 20 counts, weighted by the
counting errors. Draws Figure 13.5
(figures/fig_13_crooks_bar). Usage: python toolbox_crooks_bar.py
"""
import numpy as np
import matplotlib.pyplot as plt
import mcbook_style as S


def metropolis_move(x, k, beta, step, rng):
    """One Metropolis displacement attempt in the potential 0.5 k x^2."""
    xt = x + rng.uniform(-step, step)
    dU = 0.5 * k * (xt * xt - x * x)
    if rng.random() < np.exp(-beta * dU):
        return xt
    return x


def run_path(k0, k1, forward=True, T=1.0, n_steps=200, n_prop=3, step=1.2, n_burn=300, rng=None):
    """Accumulated work of a trajectory with Metropolis propagation."""
    rng = rng or np.random.default_rng()
    beta = 1.0 / T
    ks = np.linspace(k0, k1, n_steps + 1) if forward else np.linspace(k1, k0, n_steps + 1)
    x = 0.0
    for _ in range(n_burn):                      # Metropolis equilibration at ks[0]
        x = metropolis_move(x, ks[0], beta, step, rng)
    W = 0.0
    for i in range(n_steps):
        k_curr, k_next = ks[i], ks[i + 1]
        W += 0.5 * (k_next - k_curr) * x * x      # perturbation step (work)
        for _ in range(n_prop):                   # propagation step: Metropolis MC
            x = metropolis_move(x, k_next, beta, step, rng)
    return W


def simulate(k0=1.0, k1=4.0, n_paths=2000, T=1.0, n_steps=200, n_prop=3, step=1.2, rng=None):
    rng = rng or np.random.default_rng()
    Wf = np.array([run_path(k0, k1, True, T, n_steps, n_prop, step, rng=rng) for _ in range(n_paths)])
    Wr = np.array([run_path(k0, k1, False, T, n_steps, n_prop, step, rng=rng) for _ in range(n_paths)])
    return Wf, Wr


def bar_delta_f(Wf, Wr, beta=1.0):
    """Bennett estimator (BAR) by bisection of the self-consistency condition."""
    def g(dF):
        a = np.sum(1.0 / (1.0 + np.exp(beta * (Wf - dF))))
        b = np.sum(1.0 / (1.0 + np.exp(beta * (Wr + dF))))
        return a - b
    lo, hi = -50.0, 50.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        hi, lo = (mid, lo) if g(lo) * g(mid) <= 0.0 else (hi, mid)
    return 0.5 * (lo + hi)


def main():
    T, k0, k1 = 1.0, 1.0, 4.0
    beta = 1.0 / T
    dF_exact = 0.5 * T * np.log(k1 / k0)
    rng = np.random.default_rng(0)
    Wf, Wr = simulate(k0, k1, n_paths=4000, T=T, n_steps=20, n_prop=1, rng=rng)
    dF_bar = bar_delta_f(Wf, Wr, beta)
    jf = -T * np.log(np.mean(np.exp(-beta * Wf)))
    jr = T * np.log(np.mean(np.exp(-beta * Wr)))
    print(f"Stiffness k0 = 1 -> k1 = 4; Delta F exact = (k_BT/2) ln 4 = {dF_exact:.4f}")
    print(f"<W_F> = {Wf.mean():.4f} (>= Delta F); <W_R> = {Wr.mean():.4f} (>= -Delta F)")
    print(f"Jarzynski forward  = {jf:.4f} | Jarzynski reverse = {jr:.4f} | BAR = {dF_bar:.4f}")
    lo = max(Wf.min(), (-Wr).min()); hi = min(Wf.max(), (-Wr).max())
    edges = np.linspace(lo, hi, 22)
    cF, _ = np.histogram(Wf, bins=edges)
    cR, _ = np.histogram(-Wr, bins=edges)
    centers = 0.5 * (edges[:-1] + edges[1:])
    mask = (cF >= 20) & (cR >= 20)                       # bins with at least 20 counts in both directions
    wts = np.sqrt(1.0 / (1.0 / cF[mask] + 1.0 / cR[mask]))
    slope, icpt = np.polyfit(centers[mask], np.log(cF[mask] / cR[mask]), 1, w=wts)
    print(f"Weighted fit of ln[P_F(W)/P_R(-W)] on the common support ({mask.sum()} bins):")
    print(f"  slope = {slope:.3f} (beta = 1), zero crossing at W = {-icpt / slope:.3f}")
    S.apply()
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.0, 4.3))
    a.hist(Wf, bins=40, density=True, histtype="stepfilled", alpha=0.35, color=S.BLUE)
    a.hist(Wf, bins=40, density=True, histtype="step", lw=1.8, color=S.BLUE, label=r"$P_F(W)$")
    a.hist(-Wr, bins=40, density=True, histtype="stepfilled", alpha=0.35, color=S.VERMILION)
    a.hist(-Wr, bins=40, density=True, histtype="step", lw=1.8, color=S.VERMILION, label=r"$P_R(-W)$")
    a.axvline(dF_exact, color=S.BLACK, ls="--", lw=1.6, label=r"exact $\Delta F$")
    a.set_xlabel("work $W/k_BT$"); a.set_ylabel("density"); a.set_title("(a) forward and reverse work")
    a.legend(loc="upper right", fontsize=10)
    b.errorbar(centers[mask], np.log(cF[mask] / cR[mask]), yerr=1.0 / wts, fmt="o", capsize=0, color=S.GREEN, mec="black", mew=0.5, label="Monte Carlo data")
    b.plot(centers, beta * (centers - dF_exact), "--", color=S.BLACK, lw=1.6, label=r"$\beta(W - \Delta F)$")
    b.set_xlabel("work $W/k_BT$"); b.set_ylabel(r"$\ln[P_F(W)/P_R(-W)]$"); b.set_title("(b) Crooks relation (13.11)")
    b.legend(loc="upper left", fontsize=10)
    fig.tight_layout()
    S.save(fig, "fig_13_crooks_bar")


if __name__ == "__main__":
    main()
