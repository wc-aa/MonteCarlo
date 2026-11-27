#!/usr/bin/env python3
"""
Toolbox (Section 4.5.3): Behler-Parrinello atom-centered symmetry functions (ACSF).
Invariant descriptors used by high-dimensional neural network potentials (HDNNP):
1. Smooth cutoff function: f_c(R) = 0.5 [cos(pi R / R_c) + 1] for R <= R_c, and 0 otherwise
2. Radial descriptor:  G_2 = sum_{j != i} exp(-eta (R_ij - R_s)^2) f_c(R_ij)
3. Angular descriptor: G_4 = 2^(1-zeta) sum_{j, k != i} (1 + lambda cos theta_ijk)^zeta
                             exp(-eta (R_ij^2 + R_ik^2 + R_jk^2)) f_c(R_ij) f_c(R_ik) f_c(R_jk)
"""

import math


def smooth_cutoff(R, R_c=6.0):
    if R >= R_c:
        return 0.0
    return 0.5 * (math.cos(math.pi * R / R_c) + 1.0)


def radial_descriptor_g2(distances, eta=0.5, R_s=0.0, R_c=6.0):
    """Radial symmetry function G_2 for a central atom."""
    g2 = 0.0
    for R in distances:
        if R < R_c:
            fc = smooth_cutoff(R, R_c)
            g2 += math.exp(-eta * (R - R_s)**2) * fc
    return g2


def angular_descriptor_g4(triplets, eta=0.05, zeta=2.0, lmbda=1.0, R_c=6.0):
    """
    Angular symmetry function G_4 for a central atom i.
    triplets is a list of tuples (R_ij, R_ik, R_jk, cos_theta).
    """
    prefactor = 2.0**(1.0 - zeta)
    g4 = 0.0
    for R_ij, R_ik, R_jk, cos_th in triplets:
        if R_ij < R_c and R_ik < R_c:
            fc_ij = smooth_cutoff(R_ij, R_c)
            fc_ik = smooth_cutoff(R_ik, R_c)
            fc_jk = smooth_cutoff(R_jk, R_c) if R_jk < R_c else 0.0

            angular_term = (1.0 + lmbda * cos_th)**zeta
            radial_term = math.exp(-eta * (R_ij**2 + R_ik**2 + R_jk**2))
            g4 += prefactor * angular_term * radial_term * fc_ij * fc_ik * fc_jk
    return g4


def main():
    # Central atom with two neighbors at 2.0 A and 2.5 A forming an angle of 104.5 deg
    R_12 = 2.0
    R_13 = 2.5
    theta_rad = math.radians(104.5)
    cos_th = math.cos(theta_rad)
    R_23 = math.sqrt(R_12**2 + R_13**2 - 2.0 * R_12 * R_13 * cos_th)

    g2_central = radial_descriptor_g2([R_12, R_13], eta=0.2, R_s=1.5, R_c=5.0)
    g4_central = angular_descriptor_g4([(R_12, R_13, R_23, cos_th)], eta=0.05, zeta=2.0, lmbda=1.0, R_c=5.0)

    print("Behler-Parrinello symmetry functions (ACSF):")
    print(f"  Radial descriptor  G_2 (R_s = 1.5 A, eta = 0.2 A^-2): {g2_central:.4f}")
    print(f"  Angular descriptor G_4 (zeta = 2.0, theta = 104.5 deg): {g4_central:.4e}")

    assert g2_central > 0.0 and g4_central > 0.0, "Symmetry functions must be strictly positive"
    print("ACSF symmetry functions checked.")


if __name__ == "__main__":
    main()
