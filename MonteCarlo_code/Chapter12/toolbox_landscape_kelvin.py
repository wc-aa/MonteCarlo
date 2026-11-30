"""
Toolbox of Section 12.7.7: an exact landscape and a macroscopic limit in a single figure.

(a) Exact enumeration of the 4 x 4 attractive lattice gas (J = 1, mu = -2J, the coexistence
chemical potential fixed by particle-hole symmetry, Equation (12.97)) at k_B T/J = 0.35, 0.45,
0.60, and 1.0. Below T_c = 0.5673 J the landscape -ln Pi(N) has two basins; the script checks the
symmetry Pi(N) = Pi(M - N) and reports the barrier. (b) The Kelvin shift, Equation (12.102), for
a slit pore with gamma_lv = 0.45, rho_l = 0.78, rho_v = 0.03 (reduced units) and contact angles of
0, 35, and 60 degrees, as a function of the width H; it vanishes as 1/H. The two panels are of
different kinds: the first is exact for a small discrete model, the second is a macroscopic limit.
Draws Figure 12.15 (figures/fig_12_landscape_kelvin). Usage: python toolbox_landscape_kelvin.py
"""
import numpy as np
import matplotlib.pyplot as plt
import mcbook_style as S
from toolbox_tmmc_exact import exact_ln_pi


def kelvin_shift(width, gamma_lv, theta_deg, rho_l, rho_v):
    return -2.0 * gamma_lv * np.cos(np.deg2rad(theta_deg)) / (width * (rho_l - rho_v))


def main():
    tc = 1.0 / (2.0 * np.log(1.0 + np.sqrt(2.0)))
    print(f"Exact T_c of the square-lattice gas: k_B T_c/J = {tc:.6f}")
    land = {}
    for t in (0.35, 0.45, 0.60, 1.0):
        ln_pi = exact_ln_pi(4, 1.0 / t, -2.0, 1.0)
        pi = np.exp(ln_pi)
        land[t] = -(ln_pi - ln_pi.max())
        barrier = ln_pi.max() - ln_pi[8]
        print(f"k_B T/J = {t:.2f}: max |Pi(N) - Pi(16 - N)| = {np.max(np.abs(pi - pi[::-1])):.1e}; "
              f"ln[Pi(peak)/Pi(8)] = {barrier:+.3f}; maxima at N = {np.argmax(pi)} and {16 - np.argmax(pi)}")
    widths = np.linspace(4.0, 80.0, 300)
    for th in (0.0, 35.0, 60.0):
        s = kelvin_shift(widths, 0.45, th, 0.78, 0.03)
        print(f"Kelvin shift, theta = {th:4.1f} deg: H = 4 -> {s[0]:.4f}; H = 40 -> {kelvin_shift(40.0, 0.45, th, 0.78, 0.03):.4f}; "
              f"H = 80 -> {s[-1]:.4f}; H * shift = {s[0] * 4:.4f} (constant)")

    S.apply()
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.0, 4.3))
    n = np.arange(17)
    for t, c in zip((0.35, 0.45, 0.60, 1.0), (S.BLUE, S.GREEN, S.ORANGE, S.VERMILION)):
        a.plot(n, land[t], "o-", color=c, lw=1.8, ms=5, label=f"$k_BT/J = {t:.2f}$")
    a.set_xlabel(r"$N$ in a $4 \times 4$ lattice gas"); a.set_ylabel(r"$-\ln \Pi(N)$ + const")
    a.set_title(r"(a) exact landscape at $\mu = -2J$")
    a.legend(loc="upper center", fontsize=10)
    for th, c in zip((0.0, 35.0, 60.0), (S.BLUE, S.GREEN, S.VERMILION)):
        b.plot(widths, kelvin_shift(widths, 0.45, th, 0.78, 0.03), color=c, lw=2.2, label=fr"$\theta = {th:.0f}^\circ$")
    b.axhline(0, color=S.BLACK, lw=1.0)
    b.set_xlabel(r"pore width $H$"); b.set_ylabel(r"$\Delta\mu_K = \mu_{\mathrm{pore}} - \mu_{\mathrm{sat}}$")
    b.set_title("(b) Kelvin limit, Equation (12.102)")
    b.legend(loc="lower right", fontsize=10)
    fig.tight_layout()
    S.save(fig, "fig_12_landscape_kelvin")


if __name__ == "__main__":
    main()
