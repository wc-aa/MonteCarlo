#!/usr/bin/env python3
"""
Toolbox (Section 4.3.4): Coulomb interactions and real-space Ewald screening.
Compares the abruptly truncated Coulomb potential with the damped real-space Ewald term
u_real(r) = (1 / (4 pi eps_0)) (q_i q_j / r) erfc(alpha r),
showing how alpha confines the direct interaction to short distances.
"""

import math


def coulomb_vacuum(q_i, q_j, r, k_coulomb=138.935):
    """Electrostatic energy in kJ/mol, r in nm, charges in units of e."""
    if r <= 0.0:
        return float('inf')
    return k_coulomb * (q_i * q_j) / r


def ewald_real_space(q_i, q_j, r, alpha=3.0, k_coulomb=138.935):
    """Damped real-space electrostatic contribution with parameter alpha (nm^-1)."""
    if r <= 0.0:
        return float('inf')
    erfc_factor = math.erfc(alpha * r)
    return k_coulomb * (q_i * q_j / r) * erfc_factor


def main():
    # Na+ (+1) and Cl- (-1) ion pair
    q_Na = 1.0
    q_Cl = -1.0
    r_c = 1.2    # cutoff at 1.2 nm
    alpha = 2.8  # standard Ewald parameter

    distances = [0.28, 0.5, 0.8, 1.15, 1.20, 1.5]
    print(f"Coulomb versus real-space Ewald (cutoff r_c = {r_c} nm, alpha = {alpha} nm^-1):")
    print(f"{'r (nm)':<8} | {'Coulomb (kJ/mol)':<22} | {'Ewald real (kJ/mol)':<22} | {'erfc(alpha*r)':<20}")
    print("-" * 78)

    for r in distances:
        coul = coulomb_vacuum(q_Na, q_Cl, r)
        ew_real = ewald_real_space(q_Na, q_Cl, r, alpha=alpha)
        erfc_val = math.erfc(alpha * r)
        print(f"{r:<8.2f} | {coul:<22.2f} | {ew_real:<22.4f} | {erfc_val:<20.6e}")

    # At r = r_c = 1.2 nm, erfc(alpha r) must be practically zero
    erfc_cut = math.erfc(alpha * r_c)
    assert erfc_cut < 1e-4, "alpha must damp the interaction to zero at the cutoff"
    print("Real-space Ewald damping checked.")
    plot_damping(r_c, alpha)


def plot_damping(r_c, alpha):
    """(a) Coulomb and real-space Ewald energies of the ion pair; (b) erfc(alpha r) for three values of alpha."""
    import matplotlib.pyplot as plt
    import mcbook_style as st
    st.apply()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.9))
    rr = [0.2 + 0.005 * k for k in range(281)]
    ax1.plot(rr, [coulomb_vacuum(1, -1, r) for r in rr], color=st.BLACK, label="Coulomb")
    ax1.plot(rr, [ewald_real_space(1, -1, r, alpha=alpha) for r in rr], color=st.BLUE, label=f"Ewald real space, $\\alpha = {alpha}$ nm$^{{-1}}$")
    ax1.axvline(r_c, color=st.GREY, ls=":", lw=1.2); ax1.text(r_c + 0.02, -400, "$r_c$", color=st.GREY)
    ax1.set_xlabel("$r$ (nm)"); ax1.set_ylabel("energy (kJ/mol)")
    ax1.set_title("(a) Na$^+$–Cl$^-$ pair"); ax1.legend(loc="lower right", fontsize=10)
    for a, c in [(2.0, st.GREEN), (alpha, st.BLUE), (3.5, st.VERMILION)]:
        ax2.semilogy(rr, [math.erfc(a * r) for r in rr], color=c, label=f"$\\alpha = {a}$ nm$^{{-1}}$")
        print(f"  erfc(alpha r_c) for alpha = {a}: {math.erfc(a * r_c):.2e}")
    ax2.axvline(r_c, color=st.GREY, ls=":", lw=1.2)
    ax2.set_ylim(1e-12, 1.5)
    ax2.set_xlabel("$r$ (nm)"); ax2.set_ylabel(r"$\mathrm{erfc}(\alpha r)$")
    ax2.set_title("(b) screening factor"); ax2.legend(loc="lower left", fontsize=10)
    fig.tight_layout()
    st.save(fig, "toolbox_coulomb_ewald_real")


if __name__ == "__main__":
    main()
