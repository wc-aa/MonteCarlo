"""
Toolbox of Section 13.6.8: umbrella sampling with and without overlap.

The double well V(x) = 0.25 (x^2 - 4)^2 at k_B T = 1 is sampled in 13 harmonic windows
0.5 K (x - x_k)^2, K = 12, centers from -2.4 to 2.4, with 15 000 Metropolis steps each, and the
profile is reconstructed with binned WHAM, Equations (13.32)-(13.33). The script reports the RMSD
of the PMF from V in |x| <= 2.6 and its sensitivity to the number of bins. It then removes the
central windows (|x_k| < 1.3), counts the empty bins, and runs WHAM from two initial guesses for
the window free energies: the relative height of the two basins follows the guess, because the
data no longer determine it. Draws Figure 13.17 (figures/fig_13_umbrella_wham).
Usage: python toolbox_umbrella_wham.py
"""
import numpy as np
import matplotlib.pyplot as plt
import mcbook_style as S


def V(x):
    return 0.25 * (x**2 - 4.0)**2


def run_window(x0, K, T=1.0, n_steps=20000, step=0.3, rng=None):
    """Metropolis MC in V(x) + 0.5 K (x-x0)^2; returns samples of x."""
    rng = rng or np.random.default_rng()
    beta = 1.0 / T
    x = x0
    samples = np.empty(n_steps)
    Ebias = lambda xx: V(xx) + 0.5 * K * (xx - x0)**2
    e = Ebias(x)
    for i in range(n_steps):
        xt = x + rng.uniform(-step, step)
        et = Ebias(xt)
        if rng.random() < np.exp(-beta * (et - e)):
            x, e = xt, et
        samples[i] = x
    return samples


def wham(all_samples, centers, K, T=1.0, bins=120, x_range=(-3.5, 3.5), n_iter=1000, tol=1e-7, f0=None):
    """Binned WHAM. Returns (x_bins, PMF) with the PMF in energy units."""
    beta = 1.0 / T
    edges = np.linspace(x_range[0], x_range[1], bins + 1)
    xc = 0.5 * (edges[:-1] + edges[1:])
    # histogram per window
    hist = np.array([np.histogram(s, bins=edges)[0] for s in all_samples], dtype=float)
    N = hist.sum(axis=1)                              # samples per window
    n_k = hist.sum(axis=0)                            # total counts per bin
    # bias factor c_ik = exp(-beta w_i(x_k))
    bias = 0.5 * K * (xc[None, :] - np.array(centers)[:, None])**2
    c = np.exp(-beta * bias)
    f = np.zeros(len(centers)) if f0 is None else np.array(f0, float)   # window free energies (initial guess)
    P = np.ones(bins) / bins
    for _ in range(n_iter):
        denom = (N[:, None] * np.exp(beta * f)[:, None] * c).sum(axis=0)
        P_new = np.where(denom > 0, n_k / denom, 0.0)
        s = P_new.sum()
        if s > 0:
            P_new /= s
        f_new = -T * np.log((c * P_new[None, :]).sum(axis=1) + 1e-300)
        f_new -= f_new[0]
        if np.max(np.abs(f_new - f)) < tol:
            f = f_new; P = P_new
            break
        f, P = f_new, P_new
    with np.errstate(divide='ignore'):
        pmf = -T * np.log(P)
    return xc, pmf


def main():
    T, K = 1.0, 12.0
    centers = np.linspace(-2.4, 2.4, 13)
    rng = np.random.default_rng(7)
    samples = [run_window(x0, K, T=T, n_steps=15000, rng=rng) for x0 in centers]
    xc, pmf = wham(samples, centers, K, T=T, bins=120)
    region = np.isfinite(pmf) & (np.abs(xc) <= 2.6)
    pmf_al = pmf - np.mean(pmf[region] - V(xc[region]))
    rmsd = np.sqrt(np.mean((pmf_al[region] - V(xc[region])) ** 2))
    print(f"Double well V(x) = 0.25 (x^2 - 4)^2, k_BT = 1; {len(centers)} windows, K = {K},")
    print("centers -2.4 ... 2.4,")
    print("15 000 Metropolis steps per window; WHAM with 120 bins on [-3.5, 3.5]")
    print(f"Complete set: RMSD(PMF - V) for |x| <= 2.6 = {rmsd:.4f}")
    for nb in (60, 240):
        xb, pb = wham(samples, centers, K, T=T, bins=nb)
        rb = np.isfinite(pb) & (np.abs(xb) <= 2.6)
        r = np.sqrt(np.mean((pb[rb] - np.mean(pb[rb] - V(xb[rb])) - V(xb[rb])) ** 2))
        print(f"  {nb:3d} bins: RMSD = {r:.4f}")
    keep = np.abs(centers) >= 1.3
    gs, gc = [s for s, k in zip(samples, keep) if k], centers[keep]
    out = {}
    for guess in (0.0, 2.0):
        xg, pg = wham(gs, gc, K, T=T, bins=120, f0=np.where(gc > 0, guess, 0.0))
        left = np.isfinite(pg) & (xg < -1.0) & (xg > -2.6)
        right = np.isfinite(pg) & (xg > 1.0) & (xg < 2.6)
        off_l = np.mean(pg[left] - V(xg[left])); off_r = np.mean(pg[right] - V(xg[right]))
        out[guess] = (xg, pg - off_l, off_r - off_l)
    n_empty = int(np.count_nonzero(~np.isfinite(out[0.0][1]) & (np.abs(xg) <= 2.6)))
    print(f"Gap: windows with |x0| < 1.3 removed, {int(keep.sum())} left; empty bins in |x| <= 2.6: {n_empty}")
    print(f"  offset right - left basin: {out[0.0][2]:+.4f} (guess 0), "
          f"{out[2.0][2]:+.4f} (guess +2); exact 0")
    S.apply()
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.0, 4.3))
    xx = np.linspace(-3.2, 3.2, 400)
    edges = np.linspace(-3.5, 3.5, 121)
    ax2 = a.twinx()
    for s in samples:
        h, _ = np.histogram(s, bins=edges)
        ax2.plot(0.5 * (edges[1:] + edges[:-1]), h / len(s), color=S.GREY, lw=0.8)
    ax2.set_ylim(0, 0.6); ax2.set_yticks([]); ax2.grid(False)
    a.plot(xx, V(xx), color=S.BLACK, lw=1.8, label="exact $V(x)$")
    a.plot(xc[region], pmf_al[region], "o", color=S.GREEN, ms=4, mec="black", mew=0.4, label="umbrella + WHAM")
    a.set_ylim(-0.3, 4.5); a.set_xlabel("$x$"); a.set_ylabel("PMF $F(x)$")
    a.set_title("(a) 13 windows (histograms in grey)"); a.legend(loc="upper center", fontsize=10)
    b.plot(xx, V(xx), color=S.BLACK, lw=1.8, label="exact $V(x)$")
    for guess, col, mk in ((0.0, S.BLUE, "o"), (2.0, S.VERMILION, "s")):
        xg, pg, _ = out[guess]
        ok = np.isfinite(pg) & (np.abs(xg) <= 2.6)
        b.plot(xg[ok], pg[ok], mk, color=col, ms=4, mec="black", mew=0.4, label=f"initial guess {guess:+.0f}")
    b.axvspan(-1.0, 1.0, color=S.GREY, alpha=0.15)
    b.set_ylim(-0.3, 4.5); b.set_xlabel("$x$"); b.set_ylabel("PMF $F(x)$")
    b.set_title("(b) central windows removed"); b.legend(loc="upper center", fontsize=10)
    fig.tight_layout()
    S.save(fig, "fig_13_umbrella_wham")


if __name__ == "__main__":
    main()
