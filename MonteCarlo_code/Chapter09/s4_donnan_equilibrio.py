#!/usr/bin/env python3
"""
Chapter 9 — Section 4: the Donnan equilibrium and its effect on ionization.

Solves the Donnan condition of Section 4.1 for a gel/phase with fixed charge
density c_fix (mol/L) in contact with a 1:1 salt reservoir at concentration
c_salt:

    Product rule:           [M+]_in [X-]_in = c_salt**2
    Electroneutrality:      [M+]_in - [X-]_in = c_fix     (polyanionic gel)

  => [X-]_in (co-ion) is the positive root of   x(x + c_fix) = c_salt**2 ,
     and the Donnan potential is   DeltaPsi_D = (kT/e) ln([X-]_in / [X-]_out).

Shows: (a) co-ion exclusion and counterion enrichment,
(b) the Donnan potential in mV and how it collapses as salt is added, and
(c) how the decoupling of the internal pH shifts the apparent pKa of a weak acid
    (pKa_app rises for a polyanion: ionization is suppressed).

This is the thermodynamic "post-processing" that goes with the explicit-ion
CpHMC of Section 4.2; in the simulation the same quantities emerge from the
ion-pair exchange moves.

Requirements: numpy, matplotlib
"""
import numpy as np
import matplotlib.pyplot as plt

KT_OVER_E_MV = 25.693          # kT/e at 298 K, in mV


def donnan_coion(c_salt, c_fix):
    """Co-ion concentration INSIDE a polyanionic gel (mol/L)."""
    # x(x + c_fix) = c_salt^2  ->  x = (-c_fix + sqrt(c_fix^2 + 4 c_salt^2))/2
    return (-c_fix + np.sqrt(c_fix ** 2 + 4 * c_salt ** 2)) / 2.0


def donnan_potential_mV(c_salt, c_fix):
    x_in = donnan_coion(c_salt, c_fix)            # co-ion inside
    return KT_OVER_E_MV * np.log(x_in / c_salt)   # < 0 for a polyanion


if __name__ == "__main__":
    c_fix = 0.10                                  # 0.1 M fixed charge (polyanion)
    c_salt = np.logspace(-3, 0, 200)              # 1 mM .. 1 M

    x_in = donnan_coion(c_salt, c_fix)            # co-ion (Cl-) inside
    m_in = x_in + c_fix                           # counterion (Na+) inside
    psi_D = donnan_potential_mV(c_salt, c_fix)

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))

    # (a) ion partitioning
    ax = axes[0]
    ax.loglog(c_salt, m_in, label=r"counterion $[M^+]_{in}$")
    ax.loglog(c_salt, x_in, label=r"co-ion $[X^-]_{in}$")
    ax.loglog(c_salt, c_salt, "k:", label=r"reservoir $c_{salt}$")
    ax.set(xlabel=r"$c_{salt}$ (M)", ylabel="internal conc. (M)",
           title="(a) Donnan partitioning")
    ax.legend(); ax.grid(alpha=0.3, which="both")

    # (b) Donnan potential
    ax = axes[1]
    ax.semilogx(c_salt, psi_D, "crimson")
    ax.axhline(0, c="gray", lw=0.8)
    ax.set(xlabel=r"$c_{salt}$ (M)", ylabel=r"$\Delta\Psi_D$ (mV)",
           title="(b) Donnan potential (collapses with salt)")
    ax.grid(alpha=0.3, which="both")

    # (c) shift of the apparent pKa from the decoupling of the internal pH
    #     pH_in = pH_res + DeltaPsi_D/(kT ln10)  ->  for an acid, pKa_app rises
    ax = axes[2]
    dpKa = -psi_D / (KT_OVER_E_MV * np.log(10))   # pKa shift (pH units)
    ax.semilogx(c_salt, dpKa, "navy")
    ax.set(xlabel=r"$c_{salt}$ (M)", ylabel=r"$\Delta pK_{a,app}$ (Donnan)",
           title="(c) Suppression of ionization")
    ax.grid(alpha=0.3, which="both")

    fig.tight_layout()
    fig.savefig("fig_s4_donnan_equilibrio.png", dpi=150)

    for cs in (0.001, 0.01, 0.15):
        print(f"c_salt={cs:6.3f} M -> [X-]_in={donnan_coion(cs, c_fix):.4f} M, "
              f"DeltaPsi_D={donnan_potential_mV(cs, c_fix):6.1f} mV")
    print("Figure saved: fig_s4_donnan_equilibrio.png")
