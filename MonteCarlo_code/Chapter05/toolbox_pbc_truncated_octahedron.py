#!/usr/bin/env python3
"""
Toolbox (Section 5.3.3): Lennard-Jones energy under periodic boundary conditions in a
truncated octahedron cell (Wigner-Seitz cell of the BCC lattice), a more
isotropic alternative to the simple cubic cell.
"""
import numpy as np


def lj_truncated_octahedron(r_i, r_j, L, sigma, epsilon, r_cut):
    """
    LJ interaction in a truncated octahedron cell inscribed in a cube of side L
    (volume = 0.5 L^3). The cutoff must satisfy r_cut <= L sqrt(3)/4.
    """
    # 1. Distance vector
    rij = r_j - r_i

    # 2. Step A: standard cubic MIC
    rij = rij - L * np.rint(rij / L)

    # 3. Step B: correction for the truncated octahedron.
    # The cell is bounded by the square faces (|r_alpha| <= L/2)
    # and the hexagonal faces (|rx| + |ry| + |rz| <= 0.75 L).
    # If the sum of absolute values exceeds 3L/4, the vector lies in a "corner"
    # of the cube that corresponds to a closer image in the BCC lattice.
    sum_abs = np.sum(np.abs(rij))

    if sum_abs > 0.75 * L:
        shift = 0.5 * L * np.sign(rij)
        rij = rij - shift

    # 4. Squared distance
    r2 = np.dot(rij, rij)

    # 5. Potential (within the cutoff)
    if r2 > r_cut**2:
        return 0.0

    inv_r2 = (sigma**2) / r2
    inv_r6 = inv_r2**3
    u_ij = 4.0 * epsilon * (inv_r6**2 - inv_r6)
    return u_ij


def main():
    L_box = 10.0
    p1 = np.array([0.0, 0.0, 0.0])
    # Corner of the enclosing cube: the cubic MIC gives sqrt(48) = 6.93,
    # but in the truncated octahedron it is a close periodic image of the center
    p2 = np.array([4.0, 4.0, 4.0])

    u_val = lj_truncated_octahedron(p1, p2, L_box, 1.0, 1.0, 2.5)
    print(f"Energy: {u_val:.4f}")


if __name__ == "__main__":
    main()
