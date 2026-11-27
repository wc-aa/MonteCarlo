#!/usr/bin/env python3
"""
Toolbox (Section 5.2.5): Lennard-Jones energy between two particles in an orthorhombic cell
under periodic boundary conditions (PBC), using the minimum image convention (MIC).
"""
import numpy as np


def lennard_jones_pbc_interaction(r_i, r_j, box_dims, sigma, epsilon, r_cut):
    """
    LJ potential energy between two particles under PBC.

    r_i, r_j       : arrays (3,) with the coordinates [x, y, z]
    box_dims       : array (3,) with the cell dimensions [Lx, Ly, Lz]
    sigma, epsilon : LJ parameters
    r_cut          : cutoff radius
    Returns u_ij (0.0 if r > r_cut).
    """
    # 0. The minimum image is unique only if r_cut <= L/2
    if r_cut > 0.5 * np.min(box_dims):
        raise ValueError("r_cut must not exceed half the smallest box length (minimum-image convention)")

    # 1. Raw distance vector
    delta_r = r_j - r_i

    # 2. Minimum image convention: np.rint rounds to the nearest integer (nint)
    delta_r = delta_r - box_dims * np.rint(delta_r / box_dims)

    # 3. Squared distance
    r2 = np.dot(delta_r, delta_r)

    # 4. Cutoff criterion
    if r2 > r_cut**2:
        return 0.0

    # 5. Lennard-Jones potential
    s2_r2 = (sigma**2) / r2
    s6_r6 = s2_r2 * s2_r2 * s2_r2
    u_ij = 4.0 * epsilon * (s6_r6**2 - s6_r6)
    return u_ij


def main():
    L = 10.0
    box = np.array([L, L, L])

    pos_1 = np.array([1.0, 1.0, 1.0])
    pos_2 = np.array([9.0, 1.2, 1.1])

    sig = 1.0
    eps = 1.0
    rc = 2.5 * sig   # r_c = 2.5 <= L/2 = 5 (the original example used sigma = 3.4, r_c = 8.5 > L/2)

    u = lennard_jones_pbc_interaction(pos_1, pos_2, box, sig, eps, rc)
    print(f"Position 1: {pos_1}")
    print(f"Position 2: {pos_2}")
    # The direct Euclidean distance is ~8.0, but with PBC it is ~2.0
    print(f"LJ energy: {u:.4f}")


if __name__ == "__main__":
    main()
