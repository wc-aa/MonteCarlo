#!/usr/bin/env python3
"""
Toolbox (Section 4.4.4): Explicit rigid water models (TIP3P, SPC/E, and TIP4P).
Compares the site architecture, partial charges, and geometry of three reference models
and computes the dipole moment of the isolated molecule.
1. TIP3P (3 sites: LJ center and charge on oxygen; charges on hydrogens)
2. SPC/E (3 sites, with the self-polarization correction)
3. TIP4P (4 sites: negative charge moved to a virtual site M on the bisector)
"""

import math

WATER_MODELS = {
    "TIP3P": {
        "r_OH": 0.09572,          # nm
        "theta_deg": 104.52,      # degrees
        "sigma_O": 0.31506,       # nm
        "epsilon_O": 0.6364,      # kJ/mol
        "q_H": 0.4170,            # e
        "q_O": -0.8340,           # e
        "d_OM": 0.0,              # no virtual site
    },
    "SPC/E": {
        "r_OH": 0.10000,
        "theta_deg": 109.47,
        "sigma_O": 0.31660,
        "epsilon_O": 0.6502,
        "q_H": 0.4238,
        "q_O": -0.8476,
        "d_OM": 0.0,
    },
    "TIP4P": {
        "r_OH": 0.09572,
        "theta_deg": 104.52,
        "sigma_O": 0.31536,
        "epsilon_O": 0.6485,
        "q_H": 0.5200,
        "q_O": 0.0,               # uncharged oxygen (LJ only)
        "q_M": -1.0400,           # negative charge on the virtual site M
        "d_OM": 0.0150,           # nm (0.15 A from O along the bisector)
    },
}


def dipole_moment_debye(model_name):
    """Dipole moment of the isolated molecule in debye."""
    m = WATER_MODELS[model_name]
    r_oh = m["r_OH"]
    theta_rad = math.radians(m["theta_deg"])
    q_h = m["q_H"]

    if m["d_OM"] == 0.0:
        # 3 sites: O at the origin, both H at z > 0
        # mu_z = 2 q_H r_OH cos(theta / 2)
        mu_e_nm = 2.0 * q_h * r_oh * math.cos(theta_rad / 2.0)
    else:
        # 4 sites: M displaced along the bisector
        d_om = m["d_OM"]
        mu_e_nm = 2.0 * q_h * (r_oh * math.cos(theta_rad / 2.0) - d_om)

    # Conversion: 1 e nm = 48.0320 D
    return mu_e_nm * 48.0320


def main():
    print("Rigid water models (TIP3P, SPC/E, TIP4P):")
    print(f"{'Model':<8} | {'r_OH (A)':<10} | {'HOH angle':<12} | {'q_O (e)':<10} | {'q_H (e)':<10} | {'Dipole (D)':<14}")
    print("-" * 75)

    for name in ["TIP3P", "SPC/E", "TIP4P"]:
        p = WATER_MODELS[name]
        q_o_str = f"{p.get('q_M', p['q_O']):.4f} (M)" if p["d_OM"] > 0 else f"{p['q_O']:.4f}"
        dipole = dipole_moment_debye(name)
        print(f"{name:<8} | {p['r_OH']*10:<10.3f} | {p['theta_deg']:<12.2f} | {q_o_str:<10} | {p['q_H']:<10.4f} | {dipole:<14.2f}")

    # The dipoles of these models (~2.18-2.35 D) exceed the gas-phase value (1.85 D)
    # to capture the mean polarization of the liquid
    assert 2.15 < dipole_moment_debye("SPC/E") < 2.45, "The SPC/E dipole must reflect bulk polarization"
    print("Water models checked.")


if __name__ == "__main__":
    main()
