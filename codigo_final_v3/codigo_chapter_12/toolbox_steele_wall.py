"""
Toolbox of Section 12.2.3: auditing a continuous wall.

Implements the Steele 10-4-3 potential, Equation (12.8), and the slit pore built from two
identical walls, Equation (12.9), and applies four checks: strong repulsion near the wall, an
attractive minimum, a tail that approaches -z^-3 (logarithmic slope between z = 80 and 320), and
the symmetry of the pore about H/2. The parameters are illustrative, in consistent units
(rho_s = 0.114, eps_sf = 1, sigma_sf = 3.4, Delta = 3.35, H = 30). All the energy functions
receive the same parameters; a deliberate error evaluates one wall of the pore with a default
eps_sf of 0.8, as an inherited code did in some of its moves, and the symmetry test detects it.
Draws Figure 12.4 (figures/fig_12_steele_wall). Usage: python toolbox_steele_wall.py
"""
import numpy as np
import matplotlib.pyplot as plt
import mcbook_style as S

PARAMS = dict(rho_s=0.114, epsilon_sf=1.0, sigma_sf=3.4, delta=3.35)


def steele_1043(z, rho_s, epsilon_sf, sigma_sf, delta):
    z = np.asarray(z, float)
    if np.any(z <= 0):
        raise ValueError("z must be positive")
    pref = 2.0 * np.pi * rho_s * epsilon_sf * sigma_sf ** 2 * delta
    return pref * (0.4 * (sigma_sf / z) ** 10 - (sigma_sf / z) ** 4
                   - sigma_sf ** 4 / (3.0 * delta * (z + 0.61 * delta) ** 3))


def slit_potential(z, width, **p):
    z = np.asarray(z, float)
    if np.any((z <= 0) | (z >= width)):
        raise ValueError("The points must lie inside the pore")
    return steele_1043(z, **p) + steele_1043(width - z, **p)


def main():
    width = 30.0
    z = np.linspace(2.6, width - 2.6, 2001)
    u_wall = steele_1043(z, **PARAMS)
    u_slit = slit_potential(z, width, **PARAMS)
    k = np.argmin(u_wall)
    print(f"Repulsion: U(z = 2.5) = {steele_1043(2.5, **PARAMS):+.3f}")
    print(f"Minimum of one wall: U = {u_wall[k]:.4f} at z = {z[k]:.3f} (z/sigma_sf = {z[k] / PARAMS['sigma_sf']:.3f})")
    zt = np.array([80.0, 160.0, 320.0])
    slopes = np.diff(np.log(-steele_1043(zt, **PARAMS))) / np.diff(np.log(zt))
    print(f"Logarithmic slopes of the tail (80-160, 160-320): {slopes[0]:.3f}, {slopes[1]:.3f} (limit -3)")
    asym = np.max(np.abs(u_slit - u_slit[::-1]))
    print(f"Pore symmetry, max |U(z) - U(H - z)|: {asym:.1e}")
    bad = steele_1043(z, **PARAMS) + steele_1043(width - z, **dict(PARAMS, epsilon_sf=0.8))
    print(f"Deliberate error (eps_sf = 0.8 for the second wall): max |U(z) - U(H - z)| = "
          f"{np.max(np.abs(bad - bad[::-1])):.3f}")
    assert u_wall.min() < 0 and np.all(np.abs(slopes + 3) < 0.2) and asym < 1e-10

    S.apply()
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.plot(z, u_slit, color=S.VERMILION, lw=2.6, label=r"slit pore, $H = 30$, Eq. (12.9)")
    ax.plot(z, u_wall, "--", color=S.BLUE, lw=2.0, label="one wall at $z = 0$, Eq. (12.8)")
    ax.axhline(0, color=S.BLACK, lw=1.0)
    ax.axvline(width / 2, color=S.GREY, ls=":", lw=1.4)
    ax.set_ylim(1.15 * u_slit.min(), 3.0)
    ax.set_xlim(0, width)
    ax.set_xlabel(r"normal distance $z$")
    ax.set_ylabel(r"$U(z)/\epsilon_{sf}$")
    ax.legend(loc="lower center")
    fig.tight_layout()
    S.save(fig, "fig_12_steele_wall")


if __name__ == "__main__":
    main()
