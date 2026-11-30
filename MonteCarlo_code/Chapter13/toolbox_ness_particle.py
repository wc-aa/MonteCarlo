"""
Toolbox of Section 13.7.4: a current that does not decay.

An overdamped particle in the periodic potential V0 [cos(2 pi x) + cos(2 pi y)] (V0 = 1, k_B T = 1,
gamma = 1) is driven along x by a constant force, Equation (13.39), and integrated with the
Euler-Maruyama scheme, dt = 0.005. For each force, 400 independent walkers discard 2000 steps and
then measure 20 000 steps; the drift velocity of each walker is its net displacement divided by
the elapsed time, and the error is the spread among walkers. Because the potential separates and
the drive acts only along x, the x motion is a one-dimensional tilted cosine whose stationary
Fokker-Planck solution (density and current) is computed by quadrature as an independent
reference. A second start at F_drv = 3 checks that the stationary current does not remember the
initial state, and a scan of dt at F_drv = 3 and a comparison of the x marginals at dt = 0.005 and
0.00125 show the bias of the integrator, which decreases with dt. Draws Figure 13.19 (figures/fig_13_ness_particle). Usage: python toolbox_ness_particle.py
"""
import numpy as np
import matplotlib.pyplot as plt
import mcbook_style as S


def V_washboard(x, y, V0=1.0):
    """Periodic potential V0 [cos(2 pi x) + cos(2 pi y)] (period 1 in both directions)."""
    return V0 * (np.cos(2.0 * np.pi * x) + np.cos(2.0 * np.pi * y))


def force_washboard(x, y, V0=1.0, F_drive=0.0):
    """Force -grad V plus the constant drive along x."""
    fx = 2.0 * np.pi * V0 * np.sin(2.0 * np.pi * x) + F_drive
    fy = 2.0 * np.pi * V0 * np.sin(2.0 * np.pi * y)
    return fx, fy


def simulate_ness(F_drive, n_walkers=400, n_steps=20000, n_burn=2000, T=1.0, gamma=1.0, dt=0.005, V0=1.0, rng=None,
                  x_start=0.0):
    """Euler-Maruyama integration of Equation (13.39) for independent walkers.

    Returns the drift velocity of each walker (net x displacement after the transient divided by
    the elapsed time) and the folded positions x mod 1 recorded every 10 steps.
    """
    rng = rng or np.random.default_rng()
    D, amp = T / gamma, np.sqrt(2.0 * T / gamma * dt)
    x = np.full(n_walkers, float(x_start)); y = np.zeros(n_walkers)
    for _ in range(n_burn):
        fx, fy = force_washboard(x, y, V0, F_drive)
        x += fx / gamma * dt + amp * rng.normal(size=n_walkers)
        y += fy / gamma * dt + amp * rng.normal(size=n_walkers)
    x0, folded = x.copy(), []
    for i in range(n_steps):
        fx, fy = force_washboard(x, y, V0, F_drive)
        x += fx / gamma * dt + amp * rng.normal(size=n_walkers)
        y += fy / gamma * dt + amp * rng.normal(size=n_walkers)
        if i % 10 == 0:
            folded.append(np.mod(x, 1.0))
    return (x - x0) / (n_steps * dt), np.concatenate(folded)


def stationary_fp(F_drive, T=1.0, gamma=1.0, V0=1.0, n=2000):
    """Stationary Fokker-Planck solution of the tilted cosine U(x) = V0 cos(2 pi x) - F x (period 1).

    p(x) = N e^{-U(x)/T} int_x^{x+1} e^{U(y)/T} dy, normalized on one period; the constant current is
    J = D N (1 - e^{-F/T}), and the drift velocity is J times the period.
    """
    beta, D = 1.0 / T, T / gamma
    x = (np.arange(n) + 0.5) / n
    U = lambda z: V0 * np.cos(2.0 * np.pi * z) - F_drive * z
    s = (np.arange(n) + 0.5) / n
    inner = np.array([np.mean(np.exp(beta * U(xi + s))) for xi in x])
    p = np.exp(-beta * U(x)) * inner
    N = 1.0 / np.mean(p)
    return x, N * p, D * N * (1.0 - np.exp(-beta * F_drive))


def main(seed=2026):
    rng = np.random.default_rng(seed)
    T, gamma, dt = 1.0, 1.0, 0.005
    print("Overdamped particle in V0[cos(2 pi x) + cos(2 pi y)], V0 = k_BT = gamma = 1")
    print("dt = 0.005; 400 walkers, 2000 steps discarded, 20 000 measured per force")
    print("  F_drv    <v_x> +/- error       Fokker-Planck    free drift F/gamma")
    forces = [0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0]
    vm, ve, vfp, marg = [], [], [], {}
    for f in forces:
        v, fold = simulate_ness(f, T=T, gamma=gamma, dt=dt, rng=rng)
        _, _, j = stationary_fp(f, T, gamma)
        vm.append(v.mean()); ve.append(v.std(ddof=1) / np.sqrt(len(v))); vfp.append(j)
        marg[f] = fold
        print(f"  {f:5.1f}   {v.mean():+8.4f} +/- {ve[-1]:.4f}      {j:8.4f}        {f / gamma:6.2f}")
    v1, _ = simulate_ness(3.0, n_walkers=200, T=T, gamma=gamma, dt=dt, rng=rng, x_start=0.5)
    print(f"Start at x = 0.5 instead of 0, F_drv = 3: <v_x> = {v1.mean():.4f} +/- {v1.std(ddof=1) / np.sqrt(len(v1)):.4f}")
    print("Time-step bias at F_drv = 3 (1000 walkers, total time 100, transient 10):")
    for d in (0.02, 0.01, 0.005, 0.0025):
        v, _ = simulate_ness(3.0, n_walkers=1000, n_steps=int(round(100 / d)), n_burn=int(round(10 / d)), dt=d, rng=rng)
        print(f"  dt = {d:<6}  <v_x> = {v.mean():.4f} +/- {v.std(ddof=1) / np.sqrt(len(v)):.4f}; "
              f"minus Fokker-Planck {v.mean() - stationary_fp(3.0, T, gamma)[2]:+.4f}")
    edges = np.linspace(0.0, 1.0, 41)
    print("Largest deviation of the histogram of x mod 1 (40 bins) from Fokker-Planck")
    print("(400 walkers, time 100):")
    marg = {}
    for f in (0.0, 3.0, 8.0):
        xg, pg, _ = stationary_fp(f, T, gamma, n=4000)
        ref = np.array([pg[(xg >= lo) & (xg < hi)].mean() for lo, hi in zip(edges[:-1], edges[1:])])
        line = f"  F_drv = {f:3.0f}:"
        for d in (0.005, 0.00125):
            _, fold = simulate_ness(f, n_walkers=400, n_steps=int(round(100 / d)), n_burn=int(round(10 / d)), dt=d, rng=rng)
            h, _ = np.histogram(fold, bins=edges, density=True)
            marg[(f, d)] = h
            line += f"  dt = {d:<7} {np.max(np.abs(h - ref)):.3f}"
        print(line)
    S.apply()
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.0, 4.3))
    ff = np.linspace(0.0, 12.0, 61)
    a.plot(ff, [stationary_fp(f, T, gamma)[2] for f in ff], color=S.BLACK, lw=1.6, label="stationary Fokker-Planck")
    a.plot(ff, ff / gamma, color=S.GREY, ls="--", lw=1.4, label=r"free drift $F_{\mathrm{drv}}/\gamma$")
    a.errorbar(forces, vm, yerr=ve, fmt="o", color=S.BLUE, mec="black", mew=0.5, capsize=3, label="Langevin walkers")
    a.set_xlabel(r"driving force $F_{\mathrm{drv}}$"); a.set_ylabel(r"drift velocity $\langle v_x \rangle$")
    a.set_title("(a) current against force"); a.legend(loc="upper left", fontsize=10)
    for f, col in ((0.0, S.BLUE), (3.0, S.VERMILION), (8.0, S.GREEN)):
        h = marg[(f, 0.00125)]
        b.plot(0.5 * (edges[1:] + edges[:-1]), h, "o", color=col, ms=4, mec="black", mew=0.4)
        xg, pg, _ = stationary_fp(f, T, gamma)
        b.plot(xg, pg, color=col, lw=1.6, label=fr"$F_{{\mathrm{{drv}}}} = {f:.0f}$")
    b.set_xlabel(r"$x$ (mod 1)"); b.set_ylabel(r"stationary density $p_s(x)$")
    b.set_title(r"(b) marginal along the drive, $\Delta t = 0.00125$"); b.legend(loc="lower center", fontsize=10)
    fig.tight_layout()
    S.save(fig, "fig_13_ness_particle")


if __name__ == "__main__":
    main()
