"""
Toolbox of Section 14.2.7: a Slater-Jastrow helium atom.

Two electrons in the field of a nucleus with Z = 2, trial function e^{-2 r1} e^{-2 r2} e^{J(r12)} with the
Pade-Jastrow factor J = r12/[2(1 + b r12)], which satisfies the electron-nucleus cusp through the orbitals
and the electron-electron cusp J'(0) = 1/2, Equation (14.13). The local energy is Equation (14.14). The
script first evaluates the case without Jastrow factor (E_L = -Z^2 + 1/r12), exactly by quadrature and
by direct sampling, and then scans b from
0.05 to 1.2 with 2000 Metropolis walkers per value, reporting the energy with a block error, the variance
of E_L, and the acceptance; the values of b that minimize the energy and the variance are compared with
the exact and Hartree-Fock energies. Draws Figure 14.6 (figures/fig_14_vmc_helium).
Usage: python toolbox_vmc_helium.py
"""
import numpy as np
import matplotlib.pyplot as plt
import mcbook_style as S


EPS = 1e-8
Z_NUC = 2.0


def jastrow(r12, b):
    """Pade Jastrow factor J(r12) = r12 / (2(1 + b r12))."""
    return r12 / (2.0 * (1.0 + b * r12))


def jastrow_deriv(r12, b):
    """J'(r12) = 1 / (2(1 + b r12)^2). J'(0) = 1/2: exact electron-electron cusp."""
    return 1.0 / (2.0 * (1.0 + b * r12)**2)


def jastrow_second_deriv(r12, b):
    """J''(r12) = -b / (1+b r12)^3."""
    return -b / (1.0 + b * r12)**3


def log_psi(r1_vec, r2_vec, b, Z=Z_NUC):
    """ln Psi(r1,r2) = -Z(r1+r2) + J(r12)."""
    r1 = np.linalg.norm(r1_vec)
    r2 = np.linalg.norm(r2_vec)
    r12 = np.linalg.norm(r1_vec - r2_vec)
    return -Z * (r1 + r2) + jastrow(r12, b)


def local_energy(r1_vec, r2_vec, b, Z=Z_NUC):
    """
    Local energy E_L = -Z^2 - J'(r12)^2 - J''(r12) - 2J'(r12)/r12
                         + Z J'(r12) C / r12 + 1/r12
    where C = (r1.r12_vec)/r1 - (r2.r12_vec)/r2 and r12_vec = r1_vec - r2_vec.
    The electron-nucleus cusp terms Z(1/r1 + 1/r2) cancel the nuclear attraction -Z/r1 - Z/r2
    exactly, leaving only the Jastrow correlation terms and the repulsion 1/r12.
    """
    r1 = max(np.linalg.norm(r1_vec), EPS)
    r2 = max(np.linalg.norm(r2_vec), EPS)
    r12_vec = r1_vec - r2_vec
    r12 = max(np.linalg.norm(r12_vec), EPS)

    Jp = jastrow_deriv(r12, b)
    Jpp = jastrow_second_deriv(r12, b)
    C = np.dot(r1_vec, r12_vec) / r1 - np.dot(r2_vec, r12_vec) / r2

    e_local = (-Z**2 - Jp**2 - Jpp - 2.0 * Jp / r12
               + Z * Jp * C / r12 + 1.0 / r12)
    return e_local


def run_vmc_helium_walkers(b, Z=Z_NUC, n_walkers=2000, num_steps=2500, burn_in=500, delta=0.5, seed=0):
    """
    CORREGIDO (v6): the same VMC with n_walkers independent Metropolis chains moved in parallel.
    Returns the mean local energy, its block error, the variance of E_L, and the acceptance rate.
    """
    rng = np.random.default_rng(seed)

    def log_psi_w(r1, r2):
        r12 = np.linalg.norm(r1 - r2, axis=1)
        return -Z * (np.linalg.norm(r1, axis=1) + np.linalg.norm(r2, axis=1)) + jastrow(r12, b)

    def local_energy_w(r1, r2):
        a1 = np.maximum(np.linalg.norm(r1, axis=1), EPS)
        a2 = np.maximum(np.linalg.norm(r2, axis=1), EPS)
        v = r1 - r2
        r12 = np.maximum(np.linalg.norm(v, axis=1), EPS)
        jp, jpp = jastrow_deriv(r12, b), jastrow_second_deriv(r12, b)
        c = np.sum(r1 * v, axis=1) / a1 - np.sum(r2 * v, axis=1) / a2
        return -Z**2 - jp**2 - jpp - 2.0 * jp / r12 + Z * jp * c / r12 + 1.0 / r12

    r1 = rng.normal(0.0, 0.5, size=(n_walkers, 3))
    r2 = rng.normal(0.0, 0.5, size=(n_walkers, 3))
    lp = log_psi_w(r1, r2)
    e_steps, e2_steps, accepted = [], [], 0
    for step in range(burn_in + num_steps):
        n1 = r1 + rng.uniform(-delta, delta, size=r1.shape)
        n2 = r2 + rng.uniform(-delta, delta, size=r2.shape)
        lp_new = log_psi_w(n1, n2)
        acc = rng.random(n_walkers) < np.exp(np.minimum(0.0, 2.0 * (lp_new - lp)))
        r1[acc], r2[acc], lp[acc] = n1[acc], n2[acc], lp_new[acc]
        if step >= burn_in:
            accepted += int(acc.sum())
            e = local_energy_w(r1, r2)
            e_steps.append(e.mean())
            e2_steps.append((e**2).mean())
    e_steps = np.array(e_steps)
    blocks = np.array([blk.mean() for blk in np.array_split(e_steps, 20)])
    mean_e = e_steps.mean()
    return mean_e, blocks.std(ddof=1) / np.sqrt(20), np.mean(e2_steps) - mean_e**2, accepted / (num_steps * n_walkers)


def no_jastrow_moments(n=400000, Z=Z_NUC, seed=7):
    """Exact sampling of |e^{-Z(r1 + r2)}|^2 (no Jastrow factor), for which E_L = -Z^2 + 1/r12.

    Each radius follows r^2 e^{-2 Z r}, a Gamma distribution of shape 3 and scale 1/(2Z), with an isotropic
    direction. Returns the mean and the variance of E_L and the standard error of the mean."""
    rng = np.random.default_rng(seed)
    def points():
        r = rng.gamma(3.0, 1.0 / (2.0 * Z), n)
        u = rng.normal(size=(n, 3))
        return r[:, None] * u / np.linalg.norm(u, axis=1)[:, None]
    r12 = np.linalg.norm(points() - points(), axis=1)
    el = -Z ** 2 + 1.0 / r12
    return el.mean(), el.var(), el.std() / np.sqrt(n)


def no_jastrow_exact(Z=Z_NUC):
    """<1/r12> and <1/r12^2> for two electrons in e^{-Z r} orbitals, by quadrature over the radii.

    The angular average of 1/r12^2 at fixed r1, r2 is ln[(r1 + r2)/|r1 - r2|]/(2 r1 r2)."""
    from scipy import integrate
    p = lambda r: 4.0 * Z ** 3 * r * r * np.exp(-2.0 * Z * r)
    def inner(r1):
        f = lambda r2: p(r2) * np.log((r1 + r2) / abs(r1 - r2)) / (2.0 * r1 * r2)
        return p(r1) * (integrate.quad(f, 0, r1, limit=200)[0] + integrate.quad(f, r1, np.inf, limit=200)[0])
    inv_r12_sq = integrate.quad(inner, 0, np.inf, limit=200)[0]
    return -Z ** 2 + 5.0 * Z / 8.0, inv_r12_sq - (5.0 * Z / 8.0) ** 2


def main():
    b_values = np.array([0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.8, 1.0, 1.2])
    m0, v0, s0 = no_jastrow_moments()
    print("Helium atom (Z = 2), orbitals e^{-2r}, Pade-Jastrow J = r12/[2(1 + b r12)]")
    e_ex, v_ex = no_jastrow_exact()
    print(f"No Jastrow, E_L = -Z^2 + 1/r12: exact E = {e_ex:.4f} Ha, Var(E_L) = {v_ex:.4f} Ha^2")
    print(f"  direct sample, 400 000 configurations: E = {m0:.4f} +/- {s0:.4f}, Var = {v0:.3f}")
    print("2000 walkers per value of b (block errors):")
    print("    b        E (Ha)             Var(E_L)   acceptance")
    E, dE, V = [], [], []
    for k, b in enumerate(b_values):
        e, err, var, acc = run_vmc_helium_walkers(b, seed=42 + k)
        E.append(e); dE.append(err); V.append(var)
        print(f"  {b:4.2f}   {e:.5f} +/- {err:.5f}   {var:7.4f}      {acc:.2f}")
    E, dE, V = map(np.array, (E, dE, V))
    ie, iv = np.argmin(E), np.argmin(V)
    print(f"Lowest energy: {E[ie]:.5f} Ha at b = {b_values[ie]:.2f}")
    print(f"Lowest variance: {V[iv]:.4f} Ha^2 at b = {b_values[iv]:.2f}, where E = {E[iv]:.5f} Ha")
    print("References: exact -2.903724 Ha; Hartree-Fock -2.8617 Ha")
    S.apply()
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.0, 4.3))
    a.errorbar(b_values, E, yerr=dE, fmt="o-", color=S.BLUE, mec="black", mew=0.5, lw=1.4, capsize=3, label="VMC")
    a.axhline(-2.8617, color=S.GREY, ls="--", lw=1.4, label="Hartree-Fock limit")
    a.axhline(-2.903724, color=S.BLACK, ls=":", lw=1.4, label="exact")
    a.axvline(b_values[ie], color=S.BLUE, ls=":", lw=1.0)
    a.set_xlabel("Jastrow parameter $b$"); a.set_ylabel(r"$\langle E_L \rangle$ (Ha)")
    a.set_title("(a) variational energy"); a.legend(loc="lower right", fontsize=10)
    b.plot(b_values, V, "s-", color=S.VERMILION, mec="black", mew=0.5, lw=1.4)
    b.axvline(b_values[iv], color=S.VERMILION, ls=":", lw=1.0)
    b.set_xlabel("Jastrow parameter $b$"); b.set_ylabel(r"Var$(E_L)$ (Ha$^2$)")
    b.set_title(f"(b) variance (without Jastrow: {v_ex:.2f} Ha$^2$)")
    fig.tight_layout()
    S.save(fig, "fig_14_vmc_helium")


if __name__ == "__main__":
    main()
