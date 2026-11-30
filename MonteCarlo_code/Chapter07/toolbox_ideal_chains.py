"""
Toolbox — Ideal chains: random walk and freely jointed chain (FJC)
===================================================================
Chapter 7, Monte Carlo Simulations Applied to the Study of Polymers.

Generates independent ideal chains (no interactions) and checks them against
exact results:
  * 1D random walk:  <x_N^2> = N
  * 3D FJC with N monomers (N-1 bonds of length b):
        <R^2>  = (N-1) b^2
        <Rg^2> = (N^2-1) b^2 / (6N)
  * distribution of the end-to-end distance for large N, compared with the
    Gaussian form P(R) = 4 pi R^2 (3/(2 pi n b^2))^{3/2} exp(-3R^2/(2 n b^2)),
    n = N-1 bonds.
Every chain is an independent sample, so the error bars are simple standard errors.
Usage:  python toolbox_ideal_chains.py
"""
import numpy as np
from common_plot import plt, save, log_ticks


def random_walk_1d(n_steps, rng):
    """Positions x_0 = 0, ..., x_N of a 1D walk with steps +-1."""
    return np.concatenate([[0], np.cumsum(rng.choice([-1, 1], size=n_steps))])


def fjc_chains(n_chains, n_monomers, rng, b=1.0):
    """n_chains independent FJC chains, array (n_chains, n_monomers, 3).
    Bond vectors are normalized 3D Gaussian vectors: uniform on the sphere."""
    v = rng.standard_normal((n_chains, n_monomers - 1, 3))
    v *= b / np.linalg.norm(v, axis=2, keepdims=True)
    pos = np.zeros((n_chains, n_monomers, 3))
    pos[:, 1:] = np.cumsum(v, axis=1)
    return pos


def size_observables(pos):
    """Per-chain squared end-to-end distance and squared radius of gyration."""
    R2 = np.sum((pos[:, -1] - pos[:, 0]) ** 2, axis=1)
    cm = pos.mean(axis=1, keepdims=True)
    Rg2 = np.mean(np.sum((pos - cm) ** 2, axis=2), axis=1)
    return R2, Rg2


def gaussian_PR(R, n_bonds, b=1.0):
    a = 3.0 / (2.0 * n_bonds * b * b)
    return 4 * np.pi * R**2 * (a / np.pi) ** 1.5 * np.exp(-a * R**2)


def main(seed=2026, n_chains=20000):
    rng = np.random.default_rng(seed)
    N1 = 100
    x2 = np.array([random_walk_1d(N1, rng)[-1] ** 2 for _ in range(n_chains)])
    print(f"1D random walk, N = {N1}: <x_N^2> = {x2.mean():.2f} +- {x2.std(ddof=1)/np.sqrt(n_chains):.2f}"
          f"   (exact: {N1})")
    print(f"\n{'N':>5} {'<R^2>':>16} {'(N-1)b^2':>9} {'<Rg^2>':>15} {'(N^2-1)b^2/6N':>14}")
    Ns = [10, 20, 50, 100, 200]
    ratios = []
    for N in Ns:
        R2, Rg2 = size_observables(fjc_chains(n_chains, N, rng))
        eR, eG = R2.std(ddof=1) / np.sqrt(n_chains), Rg2.std(ddof=1) / np.sqrt(n_chains)
        exR, exG = N - 1, (N * N - 1) / (6 * N)
        ratios.append((R2.mean() / exR, eR / exR, Rg2.mean() / exG, eG / exG))
        print(f"{N:>5} {R2.mean():>9.2f} +- {eR:<5.2f} {exR:>9.2f} {Rg2.mean():>8.3f} +- {eG:<5.3f} {exG:>14.3f}")
    # distribution of R for N = 101 monomers (100 bonds)
    nb = 100
    R = np.sqrt(size_observables(fjc_chains(n_chains, nb + 1, rng))[0])
    ratios = np.array(ratios)

    fig, ax = plt.subplots(1, 2, figsize=(8.6, 3.3))
    ax[0].errorbar(Ns, ratios[:, 0], ratios[:, 1], fmt="o", ms=4, capsize=2, label=r"$\langle R^2\rangle/(N-1)b^2$")
    ax[0].errorbar(Ns, ratios[:, 2], ratios[:, 3], fmt="s", ms=4, capsize=2, label=r"$\langle R_g^2\rangle/[(N^2-1)b^2/6N]$")
    ax[0].axhline(1, color="k", lw=0.8, ls="--")
    ax[0].set_xscale("log"); ax[0].set_ylim(0.95, 1.05); log_ticks(ax[0], Ns)
    ax[0].set_xlabel("number of monomers $N$"); ax[0].set_ylabel("simulation / exact")
    ax[0].legend(frameon=False); ax[0].set_title("(a) chain size against exact results", loc="left")
    h, e = np.histogram(R, bins=40, density=True); rc = 0.5 * (e[1:] + e[:-1])
    ax[1].plot(rc, h, "o", ms=3.5, label=f"FJC, {nb} bonds")
    rr = np.linspace(0, R.max(), 300)
    ax[1].plot(rr, gaussian_PR(rr, nb), "k-", lw=1.1, label="Gaussian $P(R)$")
    ax[1].set_xlabel(r"end-to-end distance $R/b$"); ax[1].set_ylabel(r"$P(R)$")
    ax[1].legend(frameon=False); ax[1].set_title("(b) end-to-end distribution", loc="left")
    fig.tight_layout(); save(fig, "toolbox_ideal_chains")


if __name__ == "__main__":
    main()
