"""
Toolbox of Section 13.7.7: relaxation after a quench.

A 40 x 40 Ising model (J = 1, periodic boundaries) is prepared with random spins (infinite
temperature) and evolved with single-spin Metropolis at k_B T = 1.5, below k_B T_c = 2.269, for 300
sweeps. Eight independent runs give the energy per spin and |m| after every sweep; an ordered start
at the same temperature supplies the equilibrium energy, so that the excess energy e(t) - e_eq can
be followed. Snapshots of the first run show the growing domains, and the row and column
magnetizations of the runs that remain disordered show whether they are trapped in stripes. The time axis counts Metropolis
sweeps, an algorithmic unit, and the run is too short and too small to measure a growth exponent.
Draws Figure 13.20 (figures/fig_13_quench_ising). Usage: python toolbox_quench_ising.py
"""
import numpy as np
import matplotlib.pyplot as plt
import mcbook_style as S


def energy_per_spin(spins):
    """Energy per spin of the square-lattice Ising model, J = 1, periodic boundaries."""
    return -float(np.sum(spins * (np.roll(spins, 1, 0) + np.roll(spins, 1, 1)))) / spins.size


def metropolis_sweep(spins, beta, rng):
    """L x L single-spin Metropolis attempts at randomly chosen sites."""
    L = spins.shape[0]
    acc = {4: np.exp(-4.0 * beta), 8: np.exp(-8.0 * beta)}
    ii = rng.integers(0, L, L * L); jj = rng.integers(0, L, L * L); uu = rng.random(L * L)
    for i, j, u in zip(ii, jj, uu):
        s = spins[i, j]
        de = 2 * s * (spins[(i + 1) % L, j] + spins[(i - 1) % L, j] + spins[i, (j + 1) % L] + spins[i, (j - 1) % L])
        if de <= 0 or u < acc[de]:
            spins[i, j] = -s


def run_quench(L=40, T=1.5, n_sweeps=300, seed=0, snapshots=(1, 10, 100, 300), ordered=False):
    """Quench from T = infinity (random spins), or from the ordered state, to temperature T.

    Returns the energy per spin and |m| after every sweep, and the configurations at `snapshots`.
    """
    rng = np.random.default_rng(seed)
    spins = np.ones((L, L), dtype=int) if ordered else rng.choice([-1, 1], size=(L, L))
    e, m, snaps = [], [], {}
    for t in range(1, n_sweeps + 1):
        metropolis_sweep(spins, 1.0 / T, rng)
        e.append(energy_per_spin(spins)); m.append(abs(spins.mean()))
        if t in snapshots:
            snaps[t] = spins.copy()
    return np.array(e), np.array(m), snaps


def main():
    L, T, n = 40, 1.5, 300
    print(f"Square-lattice Ising model, L = {L}, J = 1; random spins quenched to")
    print(f"k_BT = {T} (k_BT_c = 2.269) for {n} sweeps")
    runs = [run_quench(L, T, n, seed=s) for s in range(8)]
    E = np.array([r[0] for r in runs]); M = np.array([r[1] for r in runs])
    e_ord, _, _ = run_quench(L, T, n, seed=100, ordered=True, snapshots=())
    e_eq = e_ord[100:].mean()
    print(f"Equilibrium reference, ordered start (sweeps 100-300): e = {e_eq:.4f}")
    print(" sweeps    <e> over 8 runs   e - e_eq     <|m|>     |m| range across runs")
    for t in (1, 3, 10, 30, 100, 300):
        print(f"  {t:4d}      {E[:, t - 1].mean():+.4f}        {E[:, t - 1].mean() - e_eq:.4f}     {M[:, t - 1].mean():.4f}"
              f"     {M[:, t - 1].min():.3f} - {M[:, t - 1].max():.3f}")
    print(f"Runs with |m| < 0.5 after {n} sweeps: {int(np.sum(M[:, -1] < 0.5))} of 8")
    for k in np.where(M[:, -1] < 0.5)[0]:
        sp = runs[k][2][n]
        print(f"  run {k}: |m| = {M[k, -1]:.3f}; mean |m| of rows {np.mean(np.abs(sp.mean(axis=1))):.2f}, "
              f"of columns {np.mean(np.abs(sp.mean(axis=0))):.2f} (stripe)")
    S.apply()
    fig = plt.figure(figsize=(11.0, 5.6))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.0, 1.15])
    for k, t in enumerate((1, 10, 100, 300)):
        ax = fig.add_subplot(gs[0, k])
        ax.imshow(runs[0][2][t], cmap="Greys", vmin=-1, vmax=1, interpolation="nearest")
        ax.set_title(f"{t} sweep" + ("s" if t > 1 else ""), fontsize=11); ax.set_xticks([]); ax.set_yticks([])
    a = fig.add_subplot(gs[1, :2]); b = fig.add_subplot(gs[1, 2:])
    t = np.arange(1, n + 1)
    for r in E:
        a.loglog(t, r - e_eq, color=S.GREY, lw=0.6)
    a.loglog(t, E.mean(axis=0) - e_eq, color=S.BLUE, lw=1.8, label="mean of 8 runs")
    a.set_xlabel("Monte Carlo sweeps"); a.set_ylabel(r"$e(t) - e_{\mathrm{eq}}$"); a.legend(loc="lower left", fontsize=10)
    for r in M:
        b.plot(t, r, color=S.GREY, lw=0.6)
    b.plot(t, M.mean(axis=0), color=S.VERMILION, lw=1.8, label="mean of 8 runs")
    b.set_xlabel("Monte Carlo sweeps"); b.set_ylabel(r"$|m|$"); b.set_ylim(0, 1.02); b.legend(loc="upper left", fontsize=10)
    fig.tight_layout()
    S.save(fig, "fig_13_quench_ising")


if __name__ == "__main__":
    main()
