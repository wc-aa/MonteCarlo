"""
Toolbox — Local Metropolis moves for a chain with fixed bond length
====================================================================
Chapter 7, Monte Carlo Simulations Applied to the Study of Polymers.

Off-lattice chain of N beads with fixed bond length b = 1, sampled with the two local
moves that preserve bond lengths exactly:
  * end rotation: an end bead is placed uniformly on the sphere of radius b around its
    neighbor;
  * crankshaft: an interior bead is rotated by a random angle (uniform in [0, 2 pi))
    about the axis through its two neighbors (Rodrigues' formula).
Both proposals are symmetric, so the Metropolis rule min(1, exp(-dU/kT)) gives detailed
balance. Two models:
  * ideal chain (U = 0): every move is accepted and <R^2> = (N-1) b^2 exactly;
  * excluded volume: WCA repulsion (sigma = 1, eps = 1, kT = 1) between beads |i-j| >= 2.
The script checks bond conservation, the ideal-chain limit, and measures the integrated
autocorrelation time of Rg^2 (in sweeps of N attempted moves) as a function of N.
Usage:  python toolbox_local_moves.py
"""
import numpy as np
from common_plot import plt, save, log_ticks

RC2 = 2.0 ** (1.0 / 3.0)            # WCA cutoff squared, (2^{1/6} sigma)^2


def rodrigues(v, axis, angle):
    """Rotate vector v about the unit vector axis by angle."""
    c, s = np.cos(angle), np.sin(angle)
    return v * c + np.cross(axis, v) * s + axis * np.dot(axis, v) * (1 - c)


def wca_bead(pos, i, ri):
    """WCA energy of bead i at position ri with all beads |i-j| >= 2."""
    d = pos - ri
    r2 = np.einsum("ij,ij->i", d, d)
    lo, hi = max(i - 1, 0), min(i + 2, len(pos))
    r2[lo:hi] = np.inf
    m = r2 < RC2
    if not m.any():
        return 0.0
    sr6 = (1.0 / r2[m]) ** 3
    return float(np.sum(4 * (sr6 * sr6 - sr6) + 1))


def propose(pos, i, rng):
    N = len(pos)
    if i == 0 or i == N - 1:
        nb = pos[1] if i == 0 else pos[N - 2]
        v = rng.standard_normal(3)
        return nb + v / np.linalg.norm(v)
    a = pos[i + 1] - pos[i - 1]
    a /= np.linalg.norm(a)
    return pos[i - 1] + rodrigues(pos[i] - pos[i - 1], a, rng.uniform(0, 2 * np.pi))


def run(N, n_sweeps, rng, wca, n_equil):
    pos = np.column_stack([np.arange(N, dtype=float), np.zeros((N, 2))])   # straight rod
    acc = 0; tries = 0; rg2 = []
    for sweep in range(n_equil + n_sweeps):
        for _ in range(N):
            i = int(rng.integers(N))
            new = propose(pos, i, rng)
            if wca:
                dU = wca_bead(pos, i, new) - wca_bead(pos, i, pos[i])
                ok = dU <= 0 or rng.random() < np.exp(-dU)
            else:
                ok = True
            tries += 1
            if ok:
                pos[i] = new; acc += 1
        if sweep >= n_equil:
            d = pos - pos.mean(axis=0)
            rg2.append(np.mean(np.sum(d * d, axis=1)))
    bonds = np.linalg.norm(np.diff(pos, axis=0), axis=1)
    return np.array(rg2), pos, acc / tries, np.max(np.abs(bonds - 1.0))


def tau_int(x, c=6.0):
    """Integrated autocorrelation time with Sokal's automatic window (units of samples)."""
    x = x - x.mean(); n = len(x)
    f = np.fft.rfft(x, 2 * n)
    acf = np.fft.irfft(f * np.conj(f))[:n] / (np.arange(n, 0, -1) * x.var())
    tau = 0.5
    for M in range(1, n):
        tau += acf[M]
        if M >= c * tau:
            break
    return tau


def main(seed=2026):
    rng = np.random.default_rng(seed)
    Ns = [8, 16, 32]
    res = {}
    print(f"{'model':>9} {'N':>3} {'sweeps':>7} {'accept':>7} {'max|b-1|':>9} {'<Rg^2>':>8} {'tau_int (sweeps)':>17}")
    for wca in (False, True):
        for N in Ns:
            n_sw = {8: 20000, 16: 40000, 32: 80000}[N]
            rg2, pos, acc, db = run(N, n_sw, rng, wca, n_equil=n_sw // 10)
            t = tau_int(rg2)
            res[(wca, N)] = (rg2, t)
            name = "WCA" if wca else "ideal"
            print(f"{name:>9} {N:>3} {n_sw:>7} {acc:>7.3f} {db:>9.1e} {rg2.mean():>8.3f} {t:>17.1f}")
    # ideal-chain check of <R^2>, separate run with end-to-end recorded
    N = 16
    rng2 = np.random.default_rng(seed + 1)
    pos = np.column_stack([np.arange(N, dtype=float), np.zeros((N, 2))]); R2 = []
    for sweep in range(42000):
        for _ in range(N):
            i = int(rng2.integers(N)); pos[i] = propose(pos, i, rng2)
        if sweep >= 2000:
            R2.append(np.sum((pos[-1] - pos[0]) ** 2))
    R2 = np.array(R2); tR = tau_int(R2)
    err = R2.std(ddof=1) * np.sqrt(2 * tR / len(R2))
    print(f"\nIdeal chain, N = {N}: <R^2>/(N-1)b^2 = {R2.mean()/(N-1):.3f} +- {err/(N-1):.3f} (exact 1),"
          f" error with tau_int(R^2) = {tR:.1f} sweeps")
    print(f"Ideal chain, N = 16: <Rg^2> = {res[(False,16)][0].mean():.3f}, exact (N^2-1)b^2/6N = {(16*16-1)/96:.3f}")
    taus = np.array([res[(False, N)][1] for N in Ns]); tausw = np.array([res[(True, N)][1] for N in Ns])
    z = np.polyfit(np.log(Ns), np.log(taus), 1)[0]; zw = np.polyfit(np.log(Ns), np.log(tausw), 1)[0]
    print(f"tau_int(Rg^2) ~ N^z:  z = {z:.2f} (ideal), {zw:.2f} (WCA)")

    fig, ax = plt.subplots(1, 2, figsize=(8.6, 3.3))
    for wca, col in ((False, "C0"), (True, "C3")):
        rg2 = res[(wca, 32)][0][:6000]
        ax[0].plot(np.arange(len(rg2)), rg2, color=col, lw=0.6, label="WCA" if wca else "ideal")
    ax[0].axhline((32 * 32 - 1) / (6 * 32), color="k", ls="--", lw=0.8, label="ideal exact")
    ax[0].set_xlabel("sweep"); ax[0].set_ylabel(r"$R_g^2/b^2$  ($N=32$)"); ax[0].set_ylim(0, 36)
    ax[0].legend(frameon=False, loc="upper left", ncol=3); ax[0].set_title("(a) time series", loc="left")
    ax[1].loglog(Ns, taus, "o-", ms=4, label=f"ideal, slope {z:.2f}")
    ax[1].loglog(Ns, tausw, "s-", ms=4, label=f"WCA, slope {zw:.2f}")
    ax[1].set_xlabel("number of beads $N$"); ax[1].set_ylabel(r"$\tau_{int}(R_g^2)$ (sweeps)")
    ax[1].legend(frameon=False); ax[1].set_title("(b) critical slowing down", loc="left"); log_ticks(ax[1], Ns)
    fig.tight_layout(); save(fig, "toolbox_local_moves")


if __name__ == "__main__":
    main()
