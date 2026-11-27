"""
Reference Laboratory — A real chain in good solvent: from simulation to measurable properties
==============================================================================================
Chapter 7, Monte Carlo Simulations Applied to the Study of Polymers.

Off-lattice chain of N beads with fixed bond length b = 1 and WCA repulsion
(sigma = eps = kT = 1) between beads with |i - j| >= 2, sampled with the pivot algorithm:
a random interior bead k is chosen, the part of the chain after k is rotated about k by a
random axis and a random angle uniform in [0, 2 pi) (Rodrigues' formula; the proposal and its
inverse have the same probability), and the move is accepted with min(1, exp(-dU/kT)), where
dU involves only the pairs between the moved and the fixed parts.
From the stored configurations the script computes:
  1. <R^2>(N) and <Rg^2>(N), and the Flory exponent nu from their growth with N,
     compared with nu = 0.5877 +- 0.0006 for three-dimensional SAWs;
  2. the ratio <Rg^2>/<R^2>, compared with the universal value 0.1599 +- 0.0002
     (the ideal chain gives 1/6);
  3. the structure factor S(q) of the longest chain: intermediate-q slope -1/nu versus the
     Gaussian slope -2 (Debye function);
  4. the bond correlation function C(s) = <u_i . u_{i+s}>.
Usage:  python rl_real_chain_good_solvent.py        (about 10 min)
"""
import numpy as np
from scipy.optimize import curve_fit
from common_plot import plt, save, log_ticks

RC2 = 2.0 ** (1.0 / 3.0)


def wca_pairs(a, b):
    """WCA energy between all beads in a and all beads in b (arrays (na,3), (nb,3))."""
    d = a[:, None, :] - b[None, :, :]
    r2 = np.einsum("ijk,ijk->ij", d, d)
    m = r2 < RC2
    if not m.any():
        return 0.0
    sr6 = (1.0 / r2[m]) ** 3
    return float(np.sum(4 * (sr6 * sr6 - sr6) + 1))


def random_rotation(rng):
    ax = rng.standard_normal(3); ax /= np.linalg.norm(ax)
    th = rng.uniform(0, 2 * np.pi); c, s = np.cos(th), np.sin(th)
    K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    return np.eye(3) + s * K + (1 - c) * K @ K


def pivot_chain(N, n_att, rng, save_every, n_equil):
    pos = np.column_stack([np.arange(N, dtype=float), np.zeros((N, 2))])
    frames, acc = [], 0
    for t in range(n_equil + n_att):
        k = int(rng.integers(1, N - 1))
        R = random_rotation(rng)
        moved = (pos[k + 1:] - pos[k]) @ R.T + pos[k]
        fixed = pos[:k]                     # bead k is bonded to k+1: excluded from the pair sum
        dU = wca_pairs(moved, fixed) - wca_pairs(pos[k + 1:], fixed)
        if dU <= 0 or rng.random() < np.exp(-dU):
            pos[k + 1:] = moved; acc += 1
        if t >= n_equil and (t - n_equil) % save_every == 0:
            frames.append(pos.copy())
    return np.array(frames), acc / (n_equil + n_att)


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


def mean_err(x):
    t = tau_int(x)
    return x.mean(), x.std(ddof=1) * np.sqrt(2 * t / len(x))


def structure_factor(frames, q):
    N = frames.shape[1]; iu = np.triu_indices(N, 1); S = np.zeros_like(q)
    for f in frames:
        r = np.sqrt(np.sum((f[:, None, :] - f[None, :, :]) ** 2, axis=-1))[iu]
        S += (N + 2 * np.sinc(np.outer(q, r) / np.pi).sum(axis=1)) / N
    return S / len(frames)


def main(seed=2026):
    rng = np.random.default_rng(seed)
    Ns = [25, 50, 100, 200, 400]
    n_att = {25: 150000, 50: 150000, 100: 150000, 200: 150000, 400: 150000}
    res, store = {}, {}
    print(f"{'N':>4} {'accept':>7} {'<R^2>':>16} {'<Rg^2>':>15} {'<Rg^2>/<R^2>':>16}")
    for N in Ns:
        frames, acc = pivot_chain(N, n_att[N], rng, save_every=5, n_equil=5000)
        R2 = np.sum((frames[:, -1] - frames[:, 0]) ** 2, axis=1)
        cm = frames.mean(axis=1, keepdims=True)
        Rg2 = np.mean(np.sum((frames - cm) ** 2, axis=2), axis=1)
        (r2, er2), (g2, eg2) = mean_err(R2), mean_err(Rg2)
        ratio = g2 / r2; eratio = ratio * np.hypot(er2 / r2, eg2 / g2)
        res[N] = (r2, er2, g2, eg2, ratio, eratio); store[N] = frames
        print(f"{N:>4} {acc:>7.3f} {r2:>9.2f} +- {er2:<5.2f} {g2:>8.3f} +- {eg2:<5.3f} {ratio:>9.4f} +- {eratio:.4f}")
    n = np.array(Ns, dtype=float) - 1                       # number of bonds
    R2m = np.array([res[N][0] for N in Ns]); R2e = np.array([res[N][1] for N in Ns])
    G2m = np.array([res[N][2] for N in Ns]); G2e = np.array([res[N][3] for N in Ns])
    loc = [0.5 * np.log(R2m[i + 1] / R2m[i]) / np.log(n[i + 1] / n[i]) for i in range(len(n) - 1)]
    nuR = 0.5 * np.polyfit(np.log(n[2:]), np.log(R2m[2:]), 1, w=R2m[2:] / R2e[2:])[0]
    nuG = 0.5 * np.polyfit(np.log(n[2:]), np.log(G2m[2:]), 1, w=G2m[2:] / G2e[2:])[0]
    print("\nlocal exponents nu(N) from <R^2>:", " ".join(f"{v:.3f}" for v in loc))
    print(f"pure power law, N = 100-400:  nu from <R^2> = {nuR:.3f},  nu from <Rg^2> = {nuG:.3f}")
    # leading correction to scaling, <X> = A n^{2 nu} (1 + B n^{-Delta}), Delta = 0.56 (three-dimensional SAWs)
    f = lambda x, A, nu, B: A * x ** (2 * nu) * (1 + B * x ** -0.56)
    fits = {}
    for lab, y, ey in (("<R^2>", R2m, R2e), ("<Rg^2>", G2m, G2e)):
        p, c = curve_fit(f, n[1:], y[1:], sigma=ey[1:], p0=[1.0, 0.59, 0.0], absolute_sigma=True)
        fits[lab] = (p[1], np.sqrt(c[1, 1]))
        print(f"with correction to scaling (Delta = 0.56), N = 50-400:  nu from {lab} = {p[1]:.3f} +- {np.sqrt(c[1, 1]):.3f}")
    print("reference: nu = 0.5877 +- 0.0006 (three-dimensional SAWs)")
    np.savez("rl_real_chain_good_solvent.npz", N=Ns, R2=R2m, R2e=R2e, Rg2=G2m, Rg2e=G2e)
    print(f"<Rg^2>/<R^2> at N = 400: {res[400][4]:.4f} +- {res[400][5]:.4f}   (universal 0.1599; ideal chain 1/6 = 0.1667)")
    # structure factor and bond correlations for N = 400
    fr = store[400][::4]
    q = np.logspace(-2, 0.6, 40)
    S = structure_factor(fr, q)
    win = (q * np.sqrt(res[400][2]) > 3) & (q < 1.0)        # intermediate regime: q Rg >> 1, q b < 1
    slope = np.polyfit(np.log(q[win]), np.log(S[win]), 1)[0]
    print(f"S(q), N = 400: intermediate slope = {slope:.3f}   (-1/nu = {-1/0.5877:.3f}; Gaussian -2)")
    u = np.diff(store[400], axis=1); u /= np.linalg.norm(u, axis=2, keepdims=True)
    smax = 40; Cs = np.array([np.mean(np.sum(u[:, :-s or None] * u[:, s:], axis=2)) if s else 1.0 for s in range(smax)])
    print("C(s), s = 1..5:", " ".join(f"{Cs[s]:.3f}" for s in range(1, 6)))

    fig, ax = plt.subplots(2, 2, figsize=(8.6, 6.4))
    a = ax[0, 0]
    a.errorbar(n, R2m / n ** (2 * 0.5877), R2e / n ** (2 * 0.5877), fmt="o-", ms=4, capsize=2, label=r"$\langle R^2\rangle$")
    a.errorbar(n, 6 * G2m / n ** (2 * 0.5877), 6 * G2e / n ** (2 * 0.5877), fmt="s-", ms=4, capsize=2, label=r"$6\langle R_g^2\rangle$")
    a.set_xscale("log"); a.set_xlabel("number of bonds $N-1$"); a.set_ylabel(r"size $/\,(N-1)^{2\nu}$, $\nu=0.5877$")
    log_ticks(a, list(n.astype(int))); a.legend(frameon=False); a.set_title(f"(a) Flory scaling (fit: $\\nu$ = {nuR:.3f})", loc="left")
    a = ax[0, 1]
    rat = np.array([res[N][4] for N in Ns]); erat = np.array([res[N][5] for N in Ns])
    a.errorbar(n, rat, erat, fmt="o-", ms=4, capsize=2, label="simulation")
    a.axhline(0.1599, color="C3", ls="--", lw=1, label="universal SAW value 0.1599")
    a.axhline(1 / 6, color="k", ls=":", lw=1, label="ideal chain 1/6")
    a.set_xscale("log"); a.set_xlabel("number of bonds $N-1$"); a.set_ylabel(r"$\langle R_g^2\rangle/\langle R^2\rangle$")
    log_ticks(a, list(n.astype(int))); a.legend(frameon=False); a.set_title("(b) universal size ratio", loc="left")
    a = ax[1, 0]
    a.loglog(q, S, "o", ms=3.5, label="simulation, $N=400$")
    x = q * q * res[400][2]
    a.loglog(q, 400 * 2 * (np.exp(-x) + x - 1) / x**2, "k--", lw=1, label=r"Debye, same $R_g$")
    qq = q[win]; a.loglog(qq, np.exp(np.polyval(np.polyfit(np.log(qq), np.log(S[win]), 1), np.log(qq))) * 1.6, "C3-", lw=1.2,
                          label=f"slope {slope:.2f}")
    a.set_xlabel(r"$qb$"); a.set_ylabel(r"$S(q)$"); a.legend(frameon=False)
    a.set_title("(c) structure factor", loc="left")
    a = ax[1, 1]
    a.plot(np.arange(1, smax), Cs[1:], "o-", ms=3)
    a.axhline(0, color="k", lw=0.6)
    a.set_xlabel("separation along the chain $s$"); a.set_ylabel(r"$C(s)=\langle \mathbf{u}_i\cdot\mathbf{u}_{i+s}\rangle$")
    a.set_title("(d) bond correlations, $N=400$", loc="left")
    fig.tight_layout(); save(fig, "rl_real_chain_good_solvent")


if __name__ == "__main__":
    main()
