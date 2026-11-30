"""
Toolbox of Section 13.4.9: a symplectic and a nonsymplectic integrator.

Harmonic oscillator H = p^2/2 + x^2/2 started at x = 1, p = 0, integrated for 3000 steps with
velocity Verlet (symplectic, time reversible) and with explicit Euler (neither), for dt = 0.05, 0.1,
and 0.2. The script reports the largest and final energy errors, the forward-reverse test
(200 steps forward, momentum reversed, 200 steps back, distance to the initial point), and the
scaling of the Verlet error with dt, which is of order dt^2 for the bounded oscillation around the
shadow Hamiltonian of Equation (13.25). Draws Figure 13.12 (figures/fig_13_verlet_euler).
Usage: python toolbox_verlet_euler.py
"""
import numpy as np
import matplotlib.pyplot as plt
import mcbook_style as S


def energy(x, p, k=1.0, m=1.0):
    return 0.5 * p**2 / m + 0.5 * k * x**2


def integrate_verlet(x0, p0, k=1.0, m=1.0, dt=0.2, n=2000):
    """Velocity Verlet (symplectic)."""
    x, p = x0, p0
    E = np.empty(n + 1)
    E[0] = energy(x, p, k, m)
    for i in range(n):
        p_half = p - 0.5 * k * x * dt
        x = x + p_half / m * dt
        p = p_half - 0.5 * k * x * dt
        E[i + 1] = energy(x, p, k, m)
    return E


def verlet_reversibility_error(x0, p0, k=1.0, m=1.0, dt=0.2, n=2000):
    """Integrates n Verlet steps forward, reverses the momentum, integrates n steps back,
    and returns the distance to the initial phase-space point (zero up to round-off)."""
    x, p = x0, p0
    for _ in range(2):
        for _ in range(n):
            p_half = p - 0.5 * k * x * dt
            x = x + p_half / m * dt
            p = p_half - 0.5 * k * x * dt
        p = -p
    return float(np.hypot(x - x0, p - p0))


def integrate_euler(x0, p0, k=1.0, m=1.0, dt=0.2, n=2000):
    """Explicit Euler (NOT symplectic)."""
    x, p = x0, p0
    E = np.empty(n + 1)
    E[0] = energy(x, p, k, m)
    for i in range(n):
        x_new = x + p / m * dt
        p_new = p - k * x * dt
        x, p = x_new, p_new
        E[i + 1] = energy(x, p, k, m)
    return E


def euler_reversibility_error(x0, p0, k=1.0, m=1.0, dt=0.2, n=2000):
    """The same forward-reverse test for explicit Euler (not time reversible)."""
    x, p = x0, p0
    for _ in range(2):
        for _ in range(n):
            x, p = x + p / m * dt, p - k * x * dt
        p = -p
    return float(np.hypot(x - x0, p - p0))


def main():
    k, m, n = 1.0, 1.0, 3000
    x0, p0 = 1.0, 0.0
    E0 = energy(x0, p0, k, m)
    print(f"Harmonic oscillator, k = m = 1, x0 = 1, p0 = 0, H0 = {E0:.3f}; 3000 steps")
    print("  dt    Verlet max|dH|  Verlet final  Euler max|dH|  Verlet rev.  Euler rev.")
    curves = {}
    for dt in (0.05, 0.1, 0.2):
        dv = integrate_verlet(x0, p0, k, m, dt, n) - E0
        de = integrate_euler(x0, p0, k, m, dt, n) - E0
        curves[dt] = (dv, de)
        print(f"  {dt:.2f}  {np.max(np.abs(dv)):14.3e}  {dv[-1]:+12.3e}  {np.max(np.abs(de)):13.3e}  "
              f"{verlet_reversibility_error(x0, p0, k, m, dt, 200):11.1e}  {euler_reversibility_error(x0, p0, k, m, dt, 200):10.3e}")
    r = [np.max(np.abs(curves[d][0])) for d in (0.05, 0.1, 0.2)]
    print(f"Verlet max|dH| ratio when dt doubles: {r[1] / r[0]:.2f} and {r[2] / r[1]:.2f} (order dt^2 -> 4)")
    S.apply()
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.0, 4.3))
    steps = np.arange(n + 1)
    env = lambda d: np.abs(d[1:]).reshape(-1, 25).max(axis=1)
    a.semilogy(steps[25::25], env(curves[0.2][1]), color=S.VERMILION, lw=1.8, label="explicit Euler")
    a.semilogy(steps[25::25], env(curves[0.2][0]), color=S.BLUE, lw=1.8, label="velocity Verlet")
    a.set_xlabel("integration step"); a.set_ylabel(r"largest $|H - H_0|$ per 25 steps"); a.set_title(r"(a) $\Delta t = 0.2$")
    a.set_ylim(1e-4, 1e56); a.legend(loc="center right", fontsize=10)
    for dt, col in zip((0.05, 0.1, 0.2), (S.GREEN, S.ORANGE, S.BLUE)):
        b.plot(steps[:400], curves[dt][0][:400], color=col, lw=1.6, label=fr"$\Delta t = {dt}$")
    b.set_xlabel("integration step"); b.set_ylabel(r"$\Delta H$, velocity Verlet")
    b.set_title("(b) bounded oscillation"); b.legend(loc="upper right", fontsize=10)
    fig.tight_layout()
    S.save(fig, "fig_13_verlet_euler")


if __name__ == "__main__":
    main()
