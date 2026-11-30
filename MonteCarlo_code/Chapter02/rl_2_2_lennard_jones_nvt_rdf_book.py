"""
Reference Laboratory 2.2 (book run): Lennard-Jones fluid in the NVT ensemble and
its radial distribution function g(r).

Same model and state point as the author's script s2_lennard_jones_nvt_rdf.py
(N = 256, rho* = 0.85, T* = 1.0, truncated LJ with r_c = 2.5 sigma, bins of 0.05 sigma,
g(r) up to L/2). Changes with respect to that script (sampling only, no change in the model):
  1. The run is counted in sweeps (one sweep = N single-particle trial moves);
     the original counted single moves (5000 moves ~ 20 attempts per particle).
  2. The particles start on an FCC lattice instead of random, overlapping positions.
  3. The maximum displacement is tuned during equilibration (target acceptance ~40%)
     and then frozen; the original used 0.1 L ~ 0.67 sigma (acceptance 11%).
  4. g(r) is accumulated once per sweep, not after every single move.
  5. Energy differences and distances are vectorized with NumPy (same formulas).
"""
import csv
import numpy as np
import bookstyle
import matplotlib.pyplot as plt

SEED = 2026
N, RHO, T = 256, 0.85, 1.0
EPS, SIG, RC = 1.0, 1.0, 2.5
N_EQ, N_PROD = 2000, 4000          # sweeps
DR = 0.05
L = (N / RHO) ** (1.0 / 3.0)
BETA = 1.0 / T
RC2 = RC * RC
rng = np.random.default_rng(SEED)


def fcc_lattice(n, box):
    m = int(round((n / 4) ** (1 / 3)))
    a = box / m
    base = np.array([[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]])
    cells = np.array([[i, j, k] for i in range(m) for j in range(m) for k in range(m)])
    return ((cells[:, None, :] + base[None, :, :]).reshape(-1, 3) * a)[:n]


def pair_energy(pos_i, others):
    """LJ energy of one particle with an array of others (minimum image, truncated)."""
    d = others - pos_i
    d -= L * np.round(d / L)
    r2 = np.einsum("ij,ij->i", d, d)
    r2 = r2[r2 < RC2]
    s6 = (SIG * SIG / r2) ** 3
    return np.sum(4.0 * EPS * (s6 * s6 - s6))


def total_energy(pos):
    return 0.5 * sum(pair_energy(pos[i], np.delete(pos, i, axis=0)) for i in range(N))


def sweep(pos, delta):
    acc = 0
    for _ in range(N):
        i = rng.integers(N)
        others = np.delete(pos, i, axis=0)
        old = pos[i]
        new = (old + delta * (2.0 * rng.random(3) - 1.0)) % L
        dU = pair_energy(new, others) - pair_energy(old, others)
        if dU <= 0.0 or rng.random() < np.exp(-BETA * dU):
            pos[i] = new
            acc += 1
    return acc / N


def rdf_histogram(pos, nbins, rmax):
    d = pos[:, None, :] - pos[None, :, :]
    d -= L * np.round(d / L)
    r = np.sqrt(np.einsum("ijk,ijk->ij", d, d))[np.triu_indices(N, 1)]
    h, _ = np.histogram(r[r < rmax], bins=nbins, range=(0.0, nbins * DR))
    return h


def main():
    pos = fcc_lattice(N, L)
    delta = 0.1 * SIG
    for s in range(N_EQ):
        a = sweep(pos, delta)
        if s % 10 == 0:                      # tune only during equilibration
            delta *= 1.05 if a > 0.40 else 0.95
    rmax = L / 2.0
    nbins = int(rmax / DR)
    hist = np.zeros(nbins)
    acc_sum, e_samples = 0.0, []
    for s in range(N_PROD):
        acc_sum += sweep(pos, delta)
        hist += rdf_histogram(pos, nbins, rmax)
        if s % 20 == 0:
            e_samples.append(total_energy(pos) / N)
    r_lo = np.arange(nbins) * DR
    shell = 4.0 / 3.0 * np.pi * ((r_lo + DR) ** 3 - r_lo ** 3)
    g = 2.0 * hist / (N * RHO * shell * N_PROD)
    r = r_lo + DR / 2
    u_tail = 8.0 / 3.0 * np.pi * RHO * EPS * SIG ** 3 * ((SIG / RC) ** 9 / 3.0 - (SIG / RC) ** 3)
    with open("rl_2_2_lj_gr.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["r_over_sigma", "g_r"]); w.writerows(zip(r, g))
    k = np.argmax(g)
    e = np.array(e_samples)
    print(f"N = {N}, rho* = {RHO}, T* = {T}, r_c = {RC}, sweeps = {N_EQ} + {N_PROD}, seed = {SEED}")
    print(f"max displacement = {delta:.3f} sigma, acceptance = {acc_sum / N_PROD:.3f}")
    print(f"U/N (truncated) = {e.mean():.3f} +/- {e.std(ddof=1) / np.sqrt(len(e)):.3f} (naive SE); tail correction = {u_tail:.3f}")
    print(f"first peak: g = {g[k]:.2f} at r = {r[k]:.3f} sigma; g(r < 0.8 sigma) max = {g[r < 0.8].max():.3f}")

    bookstyle.apply()
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    ax.axhline(1.0, color=bookstyle.GREY, ls="--", lw=0.9)
    ax.plot(r, g, "-", color=bookstyle.RED, lw=1.6)
    ax.set_xlabel(r"$r/\sigma$")
    ax.set_ylabel(r"$g(r)$")
    ax.set_xlim(0, rmax)
    ax.set_ylim(0, None)
    fig.tight_layout()
    fig.savefig("rl_2_2_lj_gr.png")


if __name__ == "__main__":
    main()
