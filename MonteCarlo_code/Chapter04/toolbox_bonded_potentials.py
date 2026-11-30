#!/usr/bin/env python3
"""
Toolbox (Section 4.2.9): Class I bonded intramolecular potentials.
1. Harmonic bond stretching:   U_bond = 0.5 k_b (r - r_0)^2
2. Morse potential:            U_Morse = D_e [1 - exp(-a (r - r_0))]^2
3. Harmonic angle bending:     U_angle = 0.5 k_theta (theta - theta_0)^2
4. OPLS/AMBER periodic torsion:
   U_dih(phi) = 0.5 [V_1 (1 + cos phi) + V_2 (1 - cos 2phi) + V_3 (1 + cos 3phi)]
"""

import math


def harmonic_bond_energy(r, r_0=1.53, k_b=600.0):
    """Harmonic bond energy in kcal/mol, r in A, k_b in kcal/(mol A^2)."""
    dr = r - r_0
    return 0.5 * k_b * dr * dr


def morse_bond_energy(r, r_0=1.53, D_e=85.0, a=1.8):
    """Anharmonic Morse potential with finite dissociation energy D_e (kcal/mol)."""
    term = 1.0 - math.exp(-a * (r - r_0))
    return D_e * term * term


def angle_bending_energy(theta_rad, theta_0_rad=1.911, k_theta=100.0):
    """Harmonic angle energy in kcal/mol, angles in radians."""
    dtheta = theta_rad - theta_0_rad
    return 0.5 * k_theta * dtheta * dtheta


def periodic_torsion_energy(phi_rad, V1=1.3, V2=-0.2, V3=3.1):
    """
    Standard periodic (Fourier) dihedral potential for a C-C bond in alkanes.
    phi = pi (180 deg) corresponds to the trans conformation.
    """
    u = 0.5 * (
        V1 * (1.0 + math.cos(phi_rad)) +
        V2 * (1.0 - math.cos(2.0 * phi_rad)) +
        V3 * (1.0 + math.cos(3.0 * phi_rad))
    )
    return u


def main():
    # 1. Harmonic versus Morse for a C-C bond (r_0 = 1.53 A)
    r_eq = 1.53
    r_stretch = 2.20  # large elongation

    u_harm_eq = harmonic_bond_energy(r_eq)
    u_harm_stretch = harmonic_bond_energy(r_stretch)
    u_morse_stretch = morse_bond_energy(r_stretch, D_e=85.0, a=1.8)

    print("Class I bonded potentials:")
    print(f"  Harmonic bond at equilibrium (r = 1.53 A): {u_harm_eq:.4f} kcal/mol")
    print(f"  Harmonic bond stretched (r = 2.20 A):      {u_harm_stretch:.2f} kcal/mol (parabolic divergence)")
    print(f"  Morse bond stretched (r = 2.20 A):         {u_morse_stretch:.2f} kcal/mol (asymptote D_e = 85)")
    assert u_morse_stretch < 85.0, "The Morse energy cannot exceed the dissociation energy D_e"

    # 2. Harmonic C-C-C angle
    u_ang = angle_bending_energy(math.radians(115.0), theta_0_rad=math.radians(109.5))
    print(f"  C-C-C angle bent to 115 deg:               {u_ang:.4f} kcal/mol")

    # 3. Periodic torsion: trans (180 deg), gauche (60 deg), cis (0 deg)
    u_trans = periodic_torsion_energy(math.pi)
    u_gauche = periodic_torsion_energy(math.radians(60.0))
    u_cis = periodic_torsion_energy(0.0)

    print("Periodic Fourier torsion (alkanes):")
    print(f"  trans  (phi = 180 deg): {u_trans:.3f} kcal/mol (global minimum)")
    print(f"  gauche (phi = 60 deg):  {u_gauche:.3f} kcal/mol (local minimum)")
    print(f"  cis    (phi = 0 deg):   {u_cis:.3f} kcal/mol (barrier maximum)")
    assert u_trans < u_gauche < u_cis, "The order trans < gauche < cis must hold"
    print("Bonded potentials checked.")
    plot_potentials()


def plot_potentials():
    """(a) Harmonic and Morse stretching of a C-C bond; (b) periodic torsion of an alkane C-C bond."""
    import matplotlib.pyplot as plt
    import mcbook_style as st
    st.apply()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.9))
    rr = [1.1 + 0.005 * k for k in range(381)]
    ax1.plot(rr, [harmonic_bond_energy(r) for r in rr], color=st.BLUE, label="harmonic")
    ax1.plot(rr, [morse_bond_energy(r) for r in rr], color=st.VERMILION, label="Morse")
    ax1.axhline(85.0, color=st.GREY, ls="--", lw=1.2); ax1.text(2.45, 89, "$D_e$", color=st.GREY)
    ax1.set_ylim(0, 150)
    ax1.set_xlabel(r"C–C distance $r$ ($\mathrm{\AA}$)"); ax1.set_ylabel("energy (kcal/mol)")
    ax1.set_title("(a) bond stretching"); ax1.legend(loc="upper left", fontsize=10)
    ph = [k for k in range(361)]
    ax2.plot(ph, [periodic_torsion_energy(math.radians(p)) for p in ph], color=st.BLUE)
    for p, lab in [(0, "cis"), (60, "gauche"), (180, "trans"), (300, "gauche")]:
        u = periodic_torsion_energy(math.radians(p))
        ax2.plot([p], [u], "o", color=st.VERMILION, ms=6)
        ax2.annotate(lab, (p, u), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=10)
    ax2.set_xticks([0, 60, 120, 180, 240, 300, 360])
    ax2.set_ylim(-0.3, 5.0)
    ax2.set_xlabel(r"dihedral angle $\phi$ (degrees)"); ax2.set_ylabel("energy (kcal/mol)")
    ax2.set_title("(b) periodic torsion")
    fig.tight_layout()
    st.save(fig, "toolbox_bonded_potentials")


if __name__ == "__main__":
    main()
