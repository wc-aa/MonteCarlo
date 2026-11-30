"""
Toolbox — Chain observables: size, shape, and static structure factor
=======================================================================
Chapter 7, Monte Carlo Simulations Applied to the Study of Polymers.

Computes, for independent freely jointed chains (FJC) of N monomers and bond length b:
  * R^2, Rg^2, and the eigenvalues l1 <= l2 <= l3 of the gyration tensor,
    the asphericity b_asp = l3 - (l1 + l2)/2 and the prolateness c_pro = l2 - l1,
  * the orientationally averaged structure factor
        S(q) = (1/N) sum_ij sin(q r_ij)/(q r_ij),
    compared with the exact FJC result
        S(q) = (1/N) [N + 2 sum_{k=1}^{N-1} (N-k) (sin qb / qb)^k]
    (because <exp(i q.r_ij)> = (sin qb/qb)^|i-j| for independent bonds of fixed length),
    and with the continuous Debye function S(q) = N g(x), x = q^2 Rg^2,
        g(x) = 2 (e^{-x} + x - 1)/x^2,
  * the Kratky representation q^2 S(q).
Usage:  python toolbox_chain_observables.py
"""
import numpy as np
from common_plot import plt, save


def fjc_chain(N, rng, b=1.0):
    v = rng.standard_normal((N - 1, 3)); v *= b / np.linalg.norm(v, axis=1, keepdims=True)
    return np.vstack([np.zeros(3), np.cumsum(v, axis=0)])


def chain_observables(pos):
    """R^2, Rg^2, sorted eigenvalues of the gyration tensor, asphericity, prolateness."""
    d = pos - pos.mean(axis=0)
    R2 = float(np.sum((pos[-1] - pos[0]) ** 2))
    G = d.T @ d / len(pos)
    lam = np.sort(np.linalg.eigvalsh(G))
    return R2, lam.sum(), lam, lam[2] - 0.5 * (lam[0] + lam[1]), lam[1] - lam[0]


def structure_factor(pos, q):
    """S(q) averaged over orientations: (1/N) sum_ij sinc(q r_ij)."""
    N = len(pos)
    r = np.sqrt(np.sum((pos[:, None, :] - pos[None, :, :]) ** 2, axis=-1))
    iu = np.triu_indices(N, 1); r = r[iu]
    qr = np.outer(q, r)
    return (N + 2 * np.sum(np.sinc(qr / np.pi), axis=1)) / N


def S_exact_fjc(q, N, b=1.0):
    s = np.sinc(q * b / np.pi)
    k = np.arange(1, N)
    return (N + 2 * np.sum((N - k)[None, :] * s[:, None] ** k[None, :], axis=1)) / N


def debye(q, N, Rg2):
    x = q * q * Rg2
    return N * 2 * (np.exp(-x) + x - 1) / x**2


def main(seed=2026, N=200, n_chains=10000, n_sq=1500):
    rng = np.random.default_rng(seed)
    q = np.logspace(-2, 1.0, 50)
    data, Sq = [], np.zeros_like(q)
    for i in range(n_chains):
        pos = fjc_chain(N, rng)
        data.append(chain_observables(pos))
        if i < n_sq:                      # S(q) is costlier: average over the first n_sq chains
            Sq += structure_factor(pos, q)
    Sq /= n_sq
    R2 = np.array([d[0] for d in data]); Rg2 = np.array([d[1] for d in data])
    lam = np.array([d[2] for d in data]); basp = np.array([d[3] for d in data])
    se = lambda a: a.std(ddof=1) / np.sqrt(len(a))
    print(f"FJC, N = {N} monomers, {n_chains} chains (S(q) from {n_sq})")
    print(f"<R^2>  = {R2.mean():.2f} +- {se(R2):.2f}   exact (N-1)b^2 = {N-1}")
    print(f"<Rg^2> = {Rg2.mean():.3f} +- {se(Rg2):.3f}   exact (N^2-1)b^2/6N = {(N*N-1)/(6*N):.3f}")
    print(f"<Rg^2>/<R^2> = {Rg2.mean()/R2.mean():.4f}   exact (N+1)/(6N) = {(N+1)/(6*N):.4f}")
    l = lam.mean(axis=0)
    print(f"<l1> : <l2> : <l3> = 1 : {l[1]/l[0]:.2f} : {l[2]/l[0]:.2f}")
    print(f"<b_asp>/<Rg^2> = {basp.mean()/Rg2.mean():.3f}")
    Sex = S_exact_fjc(q, N)
    dev = np.max(np.abs(Sq / Sex - 1))
    print(f"max |S_sim/S_exact - 1| over {len(q)} q values = {dev:.3f}")

    fig, ax = plt.subplots(1, 2, figsize=(8.6, 3.3))
    ax[0].loglog(q, Sq, "o", ms=3.5, label="simulation")
    ax[0].loglog(q, Sex, "k-", lw=1, label="exact FJC")
    ax[0].loglog(q, debye(q, N, (N * N - 1) / (6 * N)), "C3--", lw=1, label="Debye function")
    ax[0].set_xlabel(r"$qb$"); ax[0].set_ylabel(r"$S(q)$")
    ax[0].legend(frameon=False); ax[0].set_title("(a) structure factor", loc="left")
    ax[1].plot(q, q**2 * Sq, "o", ms=3.5, label="simulation")
    ax[1].plot(q, q**2 * Sex, "k-", lw=1, label="exact FJC")
    ax[1].plot(q, q**2 * debye(q, N, (N * N - 1) / (6 * N)), "C3--", lw=1, label="Debye function")
    ax[1].set_xscale("log"); ax[1].set_xlabel(r"$qb$"); ax[1].set_ylabel(r"$q^2 S(q)\,b^2$")
    ax[1].legend(frameon=False); ax[1].set_title("(b) Kratky representation", loc="left")
    fig.tight_layout(); save(fig, "toolbox_chain_observables")


if __name__ == "__main__":
    main()
