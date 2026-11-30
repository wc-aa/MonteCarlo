"""
Reference Laboratory of Section 10.5.4 (book run): surface diffusion by KMC on a square lattice.
(a) Dilute limit: mean-square displacement of independent adatoms evaluated at common physical times,
    against the exact <r^2> = 4Dt with D = k a^2 (endpoint_msd, as in the original Toolbox 10.5).
(b) Arrhenius analysis: D at five temperatures with k = nu exp(-E_d/k_B T); the fitted slope must
    recover the imposed barrier.
(c) Finite coverage: tracer diffusion of a lattice gas with site exclusion, simulated with null events
    (each attempt picks a particle and a direction at the bound rate 4k and is accepted only if the
    target site is empty, Section 10.4.2), against the mean-field estimate D_t = D (1 - theta).
Writes rl_10_5_diffusion.csv and figures/rl_10_5_diffusion.png/.svg.
"""
import csv
import time
from math import exp, log
import random
import numpy as np
import matplotlib.pyplot as plt
import mcbook_style as S

KB_EV = 8.617333262e-5


def endpoint_msd(rate_per_direction, duration, trajectories, seed):
    """Positions of independent walkers at time `duration`; returns mean r^2 and its standard error."""
    rng = random.Random(seed)
    r2 = []
    total = 4.0 * rate_per_direction
    for _ in range(trajectories):
        x = y = 0
        t = 0.0
        while True:
            dt = -log(1.0 - rng.random()) / total          # 1 - u lies in (0, 1]: never log(0)
            if t + dt > duration:
                break
            t += dt
            d = rng.randrange(4)
            if d == 0:
                x += 1
            elif d == 1:
                x -= 1
            elif d == 2:
                y += 1
            else:
                y -= 1
        r2.append(x * x + y * y)
    v = np.asarray(r2, float)
    return v.mean(), v.std(ddof=1) / np.sqrt(trajectories)


def tracer_lattice_gas(L, theta, k, t_end, seed):
    """Tracer D of a lattice gas with exclusion (null-event KMC); unwrapped displacements of all particles."""
    rng = np.random.default_rng(seed)
    N = int(round(theta * L * L))
    occ = np.zeros((L, L), dtype=bool)
    sites = rng.choice(L * L, N, replace=False)
    pos = np.array(np.unravel_index(sites, (L, L))).T          # wrapped positions
    disp = np.zeros((N, 2), dtype=np.int64)                       # unwrapped displacements
    occ[pos[:, 0], pos[:, 1]] = True
    moves = np.array([[1, 0], [-1, 0], [0, 1], [0, -1]])
    bound = 4.0 * k * N                                            # total attempt rate
    t, acc, att = 0.0, 0, 0
    block = 200_000
    while t < t_end:
        who = rng.integers(N, size=block)
        dirs = rng.integers(4, size=block)
        dts = rng.exponential(1.0 / bound, size=block)
        for i, d, dt in zip(who, dirs, dts):
            t += dt
            if t > t_end:
                break
            att += 1
            x, y = pos[i]
            nx, ny = (x + moves[d, 0]) % L, (y + moves[d, 1]) % L
            if not occ[nx, ny]:
                occ[x, y] = False
                occ[nx, ny] = True
                pos[i] = (nx, ny)
                disp[i] += moves[d]
                acc += 1
    r2 = (disp ** 2).sum(axis=1)
    return r2.mean() / (4.0 * t_end), r2.std(ddof=1) / np.sqrt(N) / (4.0 * t_end), acc / att


def main():
    t0 = time.time()
    rows = []
    rate = 0.8
    times = np.array([1.0, 2.0, 4.0, 8.0, 16.0])
    res = [endpoint_msd(rate, tt, 4000, 20_000 + i) for i, tt in enumerate(times)]
    msd = np.array([r[0] for r in res])
    err = np.array([r[1] for r in res])
    wgt = 1.0 / err ** 2                                          # weighted fit through the origin
    slope = np.sum(wgt * times * msd) / np.sum(wgt * times ** 2)
    slope_err = 1.0 / np.sqrt(np.sum(wgt * times ** 2))
    print("(a) Dilute limit, k = 0.8 per direction (lattice units), 4000 trajectories per time")
    for tt, m, e in zip(times, msd, err):
        print(f"    t = {tt:5.1f}: <r^2> = {m:7.3f} +/- {e:.3f}   (exact 4kt = {4 * rate * tt:7.3f})")
        rows.append(("dilute", tt, m, e))
    print(f"    D from the weighted slope: {slope / 4:.4f} +/- {slope_err / 4:.4f} (exact {rate:.4f})")
    pref, barrier = 25.0, 0.12
    temps = np.array([350.0, 400.0, 450.0, 500.0, 600.0])
    D, De = [], []
    for i, Tk in enumerate(temps):
        k = pref * exp(-barrier / (KB_EV * Tk))
        m, s = endpoint_msd(k, 25.0, 3000, 30_000 + i)
        D.append(m / 100.0)
        De.append(s / 100.0)
        rows.append(("arrhenius", Tk, D[-1], De[-1]))
    D, De = np.array(D), np.array(De)
    fit, cov = np.polyfit(1 / temps, np.log(D), 1, w=D / De, cov="unscaled")   # weights 1/sigma(ln D)
    e_slope, e_icpt = np.sqrt(np.diag(cov))
    print("(b) Arrhenius: nu = 25 (lattice units), E_d = 0.12 eV, 3000 trajectories of duration 25 per temperature")
    for Tk, d, e in zip(temps, D, De):
        print(f"    T = {Tk:5.0f} K: D = {d:.4f} +/- {e:.4f}   (exact {pref * exp(-barrier / (KB_EV * Tk)):.4f})")
    exact_D = pref * np.exp(-barrier / (KB_EV * temps))
    chi2 = float(np.sum(((D - exact_D) / De) ** 2))
    print(f"    chi^2 of the five estimates against the imposed law: {chi2:.1f} for 5 degrees of freedom")
    print(f"    weighted fit: barrier {-fit[0] * KB_EV:.4f} +/- {e_slope * KB_EV:.4f} eV (imposed {barrier}); "
          f"prefactor {exp(fit[1]):.1f} +/- {exp(fit[1]) * e_icpt:.1f} (imposed {pref})")
    print("(c) Tracer diffusion with exclusion: L = 80, k = 1, t = 100, null events")
    cov = [0.05, 0.2, 0.4, 0.6, 0.8]
    Dt = []
    for j, th in enumerate(cov):
        d, e, a = tracer_lattice_gas(80, th, 1.0, 100.0, 700 + j)
        Dt.append((d, e, a))
        rows.append(("tracer", th, d, e))
        print(f"    theta = {th:.2f}: D_t/D = {d:.4f} +/- {e:.4f}; mean field 1 - theta = {1 - th:.2f}; "
              f"ratio {d / (1 - th):.3f}; acceptance of attempts {a:.3f}")
    with open("rl_10_5_diffusion.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["part", "x", "value", "error"])
        w.writerows(rows)
    plot()
    print(f"Total running time: {time.time() - t0:.0f} s")


def plot():
    data = list(csv.reader(open("rl_10_5_diffusion.csv")))[1:]
    part = {p: np.array([[float(x), float(v), float(e)] for q, x, v, e in data if q == p]) for p in ("dilute", "arrhenius", "tracer")}
    S.apply()
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(14.0, 4.2))
    d = part["dilute"]
    tt = np.linspace(0, 17, 50)
    a.plot(tt, 4 * 0.8 * tt, "--", color=S.BLACK, lw=1.6, label=r"$4Dt$, $D = k$")
    a.errorbar(d[:, 0], d[:, 1], yerr=d[:, 2], fmt="o", color=S.BLUE, mec="black", mew=0.5, ms=7, capsize=0,
               label="KMC, 4000 trajectories")
    a.set_xlabel("time $t$")
    a.set_ylabel(r"$\langle r^2 \rangle$ (lattice units)")
    a.set_title("(a)")
    a.legend()
    r = part["arrhenius"]
    fit = np.polyfit(1 / r[:, 0], np.log(r[:, 1]), 1, w=r[:, 1] / r[:, 2])
    xx = np.linspace(1 / 620, 1 / 340, 20)
    b.plot(1000 * xx, np.polyval(fit, xx), "-", color=S.VERMILION, label=r"fit: $E_d = %.3f$ eV" % (-fit[0] * KB_EV))
    b.errorbar(1000 / r[:, 0], np.log(r[:, 1]), yerr=r[:, 2] / r[:, 1], fmt="o", color=S.BLUE, mec="black", mew=0.5,
               ms=7, capsize=0, label="KMC")
    b.set_xlabel(r"$1000/T$ (K$^{-1}$)")
    b.set_ylabel(r"$\ln D$")
    b.set_title(r"(b) imposed $E_d = 0.12$ eV")
    b.legend()
    q = part["tracer"]
    th = np.linspace(0, 1, 50)
    c.plot(th, 1 - th, "--", color=S.BLACK, lw=1.6, label=r"mean field $1 - \theta$")
    c.errorbar(q[:, 0], q[:, 1], yerr=q[:, 2], fmt="s", color=S.GREEN, mec="black", mew=0.5, ms=7, capsize=0,
               label="KMC tracer, $L = 80$")
    c.set_xlabel(r"coverage $\theta$")
    c.set_ylabel(r"$D_t/D$")
    c.set_title("(c)")
    c.legend()
    fig.tight_layout()
    S.save(fig, "rl_10_5_diffusion")


if __name__ == "__main__":
    import sys
    plot() if sys.argv[1:] == ["plot"] else main()
