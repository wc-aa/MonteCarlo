"""
Toolbox of Section 12.4.6: invariances and derivatives.

(1) Smooth binary profiles rho_1(z), rho_2(z) between a dense phase (z < 0) and a dilute phase;
the dividing surface z0 is moved between -2 and 2, and the individual excesses (12.46) change
while the relative excess (12.48) stays constant. Draws Figure 12.7 (figures/fig_12_excess).
(2) The exact binomial distribution of a Langmuir lattice (M = 30, mu = -0.4, eps_s = 1.2) is used
to verify the susceptibility identity (12.61), q_st = k_B T + eps_s from Equation (12.63), and the
configurational response (12.65) against a numerical derivative of <U> with respect to T at
fixed mu, over a range of temperatures. The expression Var(U - mu N)/(k_B T^2), which belongs to a
different derivative, Equation (12.66), is shown for comparison. Draws Figure 12.9
(figures/fig_12_fluctuation_checks). Usage: python toolbox_excess_fluctuations.py
"""
from math import comb, exp

import numpy as np
import matplotlib.pyplot as plt
import mcbook_style as S


def profiles(z):
    switch = 0.5 * (1.0 - np.tanh(z / 0.75))
    rho1 = 0.12 + (0.82 - 0.12) * switch + 0.10 * np.exp(-(z / 0.65) ** 2)
    rho2 = 0.05 + (0.36 - 0.05) * switch - 0.035 * np.exp(-(z / 0.8) ** 2)
    return rho1, rho2


def gibbs_excess(z, rho, rho_alpha, rho_beta, z0):
    return float(np.trapezoid(rho - np.where(z < z0, rho_alpha, rho_beta), z))


def langmuir_moments(m, mu, eps, temp):
    beta = 1.0 / temp
    w = np.array([comb(m, n) * exp(beta * (mu + eps) * n) for n in range(m + 1)], float)
    p = w / w.sum()
    n = np.arange(m + 1, dtype=float)
    u = -eps * n
    mn, mu_e = p @ n, p @ u
    return mn, mu_e, p @ (n - mn) ** 2, p @ (u - mu_e) ** 2, p @ ((u - mu_e) * (n - mn)), p, n, u


def main():
    z = np.linspace(-8.0, 8.0, 8001)
    rho1, rho2 = profiles(z)
    z0 = np.linspace(-2.0, 2.0, 81)
    g1 = np.array([gibbs_excess(z, rho1, 0.82, 0.12, x) for x in z0])
    g2 = np.array([gibbs_excess(z, rho2, 0.36, 0.05, x) for x in z0])
    rel = g2 - g1 * (0.36 - 0.05) / (0.82 - 0.12)
    print(f"Dividing surface moved from -2 to 2: Gamma_1 from {g1[0]:+.3f} to {g1[-1]:+.3f}, Gamma_2 from {g2[0]:+.3f} "
          f"to {g2[-1]:+.3f}")
    print(f"Relative excess Gamma_2^(1) = {rel.mean():+.5f}, standard deviation over z0 = {rel.std():.1e}")

    m, mu, eps, temp = 30, -0.4, 1.2, 1.7
    mn, ue, vn, vu, cun, p, n, u = langmuir_moments(m, mu, eps, temp)
    h = 1e-5
    dn = (langmuir_moments(m, mu + h, eps, temp)[0] - langmuir_moments(m, mu - h, eps, temp)[0]) / (2 * h)
    print(f"Equation (12.62): d<N>/dmu = {dn:.8f}; beta Var(N) = {vn / temp:.8f}")
    print(f"Equation (12.63): q_st = k_B T - Cov(U,N)/Var(N) = {temp - cun / vn:.10f}; k_B T + eps_s = {temp + eps:.10f}")
    print("Equation (12.65) against a numerical derivative of <U> at fixed mu:")
    print("    T      dU/dT (numerical)   Eq. (12.65)    Var(U - mu N)/(k_B T^2)")
    temps = np.linspace(0.4, 3.0, 27)
    rows = []
    for t in temps:
        _, _, vn_t, vu_t, cun_t, p_t, n_t, u_t = langmuir_moments(m, mu, eps, t)
        dt = 1e-4
        fd = (langmuir_moments(m, mu, eps, t + dt)[1] - langmuir_moments(m, mu, eps, t - dt)[1]) / (2 * dt)
        fl = (vu_t - mu * cun_t) / t ** 2
        om = u_t - mu * n_t
        wrong = (p_t @ (om - p_t @ om) ** 2) / t ** 2
        rows.append((t, fd, fl, wrong))
    for t, fd, fl, wrong in rows[::6]:
        print(f"    {t:.2f}   {fd:12.6f}        {fl:12.6f}   {wrong:12.6f}")
    rows = np.array(rows)
    print(f"Largest |numerical - Eq. (12.65)| over 27 temperatures: {np.max(np.abs(rows[:, 1] - rows[:, 2])):.1e}")

    S.apply()
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.plot(z0, g1, color=S.BLUE, lw=2.2, label=r"$\Gamma_1(z_0)$")
    ax.plot(z0, g2, color=S.VERMILION, lw=2.2, label=r"$\Gamma_2(z_0)$")
    ax.plot(z0, rel, color=S.GREEN, lw=2.6, label=r"$\Gamma_2^{(1)}$, Eq. (12.48)")
    ax.axhline(0, color=S.BLACK, lw=1.0)
    ax.set_xlabel(r"position of the dividing surface $z_0$")
    ax.set_ylabel("surface excess")
    ax.legend(loc="upper right")
    fig.tight_layout()
    S.save(fig, "fig_12_excess")

    fig, (a, b) = plt.subplots(1, 2, figsize=(11.0, 4.3))
    mus = np.linspace(-3.5, 1.0, 46)
    var_b = [langmuir_moments(m, x, eps, temp)[2] for x in mus]
    dnb = [(langmuir_moments(m, x + h, eps, temp)[0] - langmuir_moments(m, x - h, eps, temp)[0]) / (2 * h) * temp for x in mus]
    a.plot(mus, dnb, color=S.BLACK, lw=1.8, label=r"$\partial\langle N\rangle/\partial(\beta\mu)$, numerical")
    a.plot(mus[::3], np.array(var_b)[::3], "o", color=S.BLUE, mec="black", mew=0.5, label=r"$\mathrm{Var}(N)$")
    a.set_xlabel(r"$\mu$"); a.set_ylabel("response"); a.set_title("(a) Equation (12.61)")
    a.legend(loc="upper left", fontsize=10)
    b.plot(rows[:, 0], rows[:, 1], color=S.BLACK, lw=1.8, label=r"$\partial\langle U\rangle/\partial T$, numerical")
    b.plot(rows[::2, 0], rows[::2, 2], "o", color=S.BLUE, mec="black", mew=0.5, label="Eq. (12.65)")
    b.plot(rows[:, 0], rows[:, 3], "--", color=S.VERMILION, lw=2.0, label=r"$\mathrm{Var}(U-\mu N)/k_BT^2$")
    b.set_xlabel(r"temperature $k_BT$"); b.set_ylabel(r"$C_{\mu,V}^{\mathrm{conf}}$")
    b.set_title(r"(b) response to $T$ at fixed $\mu$")
    b.legend(loc="upper right", fontsize=10)
    fig.tight_layout()
    S.save(fig, "fig_12_fluctuation_checks")


if __name__ == "__main__":
    main()
