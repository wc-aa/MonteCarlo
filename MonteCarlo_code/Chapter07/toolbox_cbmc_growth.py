"""
Toolbox — Configurational-bias growth and the Rosenbluth weight
=================================================================
Chapter 7, Monte Carlo Simulations Applied to the Study of Polymers.

Test insertion of a chain of N beads (bond length b = 1) into an equilibrated fluid of
M WCA monomers (sigma = eps = kT = 1, reduced density rho* = 0.3, periodic box). The
excess chemical potential of the chain, relative to the isolated ideal chain, is
    exp(-beta mu_ex) = < W / k^(N-1) >,
    W = exp(-beta u_1) prod_{i=2..N} sum_{j=1..k} exp(-beta u_i^(j)),
where bead 1 is placed uniformly in the box, each further bead has k trial positions on
the sphere of radius b around the previous bead, one of them is selected with probability
proportional to its Boltzmann factor, and u counts the WCA interactions with the fluid and
with the already grown beads (|i - j| >= 2). For k = 1 this is plain random insertion of an
ideal chain (Widom insertion of a chain). Every k gives the same mu_ex on average; what
changes is the variance of the estimator.
Usage:  python toolbox_cbmc_growth.py
"""
import numpy as np
from common_plot import plt, save, log_ticks

RC2 = 2.0 ** (1.0 / 3.0)


def wca_from_dists2(r2):
    m = r2 < RC2
    if not np.any(m):
        return np.zeros(r2.shape[:-1]) if r2.ndim > 1 else 0.0
    sr6 = np.where(m, 1.0 / np.where(m, r2, 1.0) ** 3, 0.0)
    return np.sum(np.where(m, 4 * (sr6 * sr6 - sr6) + 1, 0.0), axis=-1)


def equilibrate_fluid(M, rho, rng, n_sweeps=600, n_frames=100, gap=10, delta=0.25):
    L = (M / rho) ** (1 / 3)
    g = int(np.ceil(M ** (1 / 3)))
    grid = (np.indices((g, g, g)).reshape(3, -1).T[:M] + 0.5) * (L / g)
    pos = grid.copy(); frames = []; acc = 0
    for sweep in range(n_sweeps + n_frames * gap):
        for _ in range(M):
            i = int(rng.integers(M))
            new = (pos[i] + rng.uniform(-delta, delta, 3)) % L
            d_old = pos - pos[i]; d_old -= L * np.round(d_old / L)
            d_new = pos - new; d_new -= L * np.round(d_new / L)
            r2o = np.einsum("ij,ij->i", d_old, d_old); r2n = np.einsum("ij,ij->i", d_new, d_new)
            r2o[i] = r2n[i] = np.inf
            dU = wca_from_dists2(r2n) - wca_from_dists2(r2o)
            if dU <= 0 or rng.random() < np.exp(-dU):
                pos[i] = new; acc += 1
        if sweep >= n_sweeps and (sweep - n_sweeps) % gap == 0:
            frames.append(pos.copy())
    return frames, L, acc / ((n_sweeps + n_frames * gap) * M)


def grow_weight(fluid, L, N, k, rng):
    """Rosenbluth weight W / k^(N-1) for one configurational-bias insertion."""
    chain = []
    def u_ext(trials):                       # trials: (k, 3)
        d = fluid[None, :, :] - trials[:, None, :]; d -= L * np.round(d / L)
        u = wca_from_dists2(np.einsum("kij,kij->ki", d, d))
        if len(chain) >= 2:                   # intrachain, |i - j| >= 2
            c = np.array(chain[:-1])
            dc = c[None, :, :] - trials[:, None, :]; dc -= L * np.round(dc / L)
            u = u + wca_from_dists2(np.einsum("kij,kij->ki", dc, dc))
        return u
    first = rng.uniform(0, L, (1, 3))
    logW = -float(u_ext(first)[0]); chain.append(first[0])
    if not np.isfinite(logW):
        return 0.0
    for _ in range(N - 1):
        v = rng.standard_normal((k, 3)); v /= np.linalg.norm(v, axis=1, keepdims=True)
        trials = chain[-1] + v
        bf = np.exp(-u_ext(trials))
        s = bf.sum()
        if s == 0.0:
            return 0.0
        logW += np.log(s) - np.log(k)
        chain.append(trials[rng.choice(k, p=bf / s)])
    return np.exp(logW)


def main(seed=2026, M=200, rho=0.3, ins_per_frame=200):
    rng = np.random.default_rng(seed)
    frames, L, acc = equilibrate_fluid(M, rho, rng)
    print(f"WCA fluid: M = {M}, rho* = {rho}, L = {L:.3f}, displacement acceptance {acc:.2f}, {len(frames)} frames")
    ks = [1, 2, 5, 10, 20]
    out = {}
    for N in (3, 10):
        print(f"\nChain of N = {N} beads:")
        print(f"{'k':>4} {'beta mu_ex':>16} {'rel. std of W':>14} {'eff. samples':>13} {'zero weights':>13}")
        for k in ks:
            W = np.array([[grow_weight(f, L, N, k, rng) for _ in range(ins_per_frame)] for f in frames])
            fm = W.mean(axis=1)                               # frame averages
            mean, err = fm.mean(), fm.std(ddof=1) / np.sqrt(len(fm))
            ess = W.sum() ** 2 / np.sum(W * W) if W.any() else 0.0
            rel = W.std() / W.mean() if W.any() else np.inf
            if ess < 2:                                   # a handful of insertions carry all the weight
                out[(N, k)] = (np.nan, np.nan, rel)
                print(f"{k:>4} {'not determined':>16} {rel:>14.1f} {ess:>13.1f} {np.mean(W == 0):>13.4f}")
                continue
            mu, mu_err = -np.log(mean), err / mean
            out[(N, k)] = (mu, mu_err, rel)
            print(f"{k:>4} {mu:>8.3f} +- {mu_err:<6.3f} {rel:>14.1f} {ess:>13.1f} {np.mean(W == 0):>13.4f}")

    fig, ax = plt.subplots(1, 2, figsize=(8.6, 3.3))
    for N, mk in ((3, "o"), (10, "s")):
        mu = np.array([out[(N, k)][0] for k in ks]); er = np.array([out[(N, k)][1] for k in ks])
        ok = np.isfinite(mu) & np.isfinite(er)
        ax[0].errorbar(np.array(ks)[ok], mu[ok], er[ok], fmt=mk + "-", ms=4, capsize=2, label=f"$N={N}$")
        rel = np.array([out[(N, k)][2] for k in ks])
        okr = np.isfinite(rel)
        ax[1].loglog(np.array(ks)[okr], rel[okr], mk + "-", ms=4, label=f"$N={N}$")
    ax[0].set_xscale("log"); log_ticks(ax[0], ks); ax[0].set_xlabel("trial positions per bead $k$")
    ax[0].set_ylabel(r"$\beta\mu_{ex}$"); ax[0].legend(frameon=False)
    ax[0].set_title("(a) same answer for every $k$", loc="left")
    log_ticks(ax[1], ks); ax[1].set_xlabel("trial positions per bead $k$"); ax[1].set_ylabel("relative std of $W$")
    ax[1].legend(frameon=False); ax[1].set_title("(b) variance of the estimator", loc="left")
    fig.tight_layout(); save(fig, "toolbox_cbmc_growth")


if __name__ == "__main__":
    main()
