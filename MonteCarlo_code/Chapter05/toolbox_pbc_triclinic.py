#!/usr/bin/env python3
"""
Toolbox (Section 5.3.7): Lennard-Jones energy in a general triclinic cell (arbitrary cell
matrix H), which unifies the cubic, orthorhombic, truncated octahedron, and
rhombic dodecahedron cases in a single fractional-coordinate formalism.
"""
import numpy as np


def nearest_image(dr, h_matrix, h_inv=None):
    """Minimum-image vector in a general (possibly oblique) periodic cell.
    Rounding the fractional coordinates gives the nearest image only for cells that are not
    too oblique; the candidate is therefore compared with its 26 neighboring images, which
    is sufficient for reduced cells such as the rhombic dodecahedron and moderately sheared
    triclinic cells."""
    if h_inv is None:
        h_inv = np.linalg.inv(h_matrix)
    s = np.dot(h_inv, dr)
    s = s - np.rint(s)
    best = np.dot(h_matrix, s)
    best_r2 = np.dot(best, best)
    for nx in (-1, 0, 1):
        for ny in (-1, 0, 1):
            for nz in (-1, 0, 1):
                if nx == ny == nz == 0:
                    continue
                cand = np.dot(h_matrix, s + np.array([nx, ny, nz]))
                r2 = np.dot(cand, cand)
                if r2 < best_r2:
                    best, best_r2 = cand, r2
    return best


def lj_general_triclinic(r_i, r_j, h_matrix, sigma, epsilon, r_cut):
    """
    LJ interaction between two particles in a general triclinic cell.

    r_i, r_j       : arrays (3,) Cartesian coordinates
    h_matrix       : array (3, 3) cell matrix; the columns are the vectors a, b, c
    sigma, epsilon : LJ parameters
    r_cut          : cutoff radius
    """
    # 1-5. Minimum image: fractional rounding (ds = H^-1 dr, ds - nint(ds), dr = H ds) and a check
    #      of the neighboring images, because rounding alone can miss the nearest image
    #      in oblique cells (Section 5.3.6, "Validity Limit and Bekker's Algorithm")
    dr_mic = nearest_image(r_j - r_i, h_matrix)

    # 6. Squared Euclidean distance
    r2 = np.dot(dr_mic, dr_mic)

    # 7. Potential
    if r2 > r_cut**2:
        return 0.0

    sr2 = (sigma**2) / r2
    sr6 = sr2 * sr2 * sr2
    u_ij = 4.0 * epsilon * (sr6**2 - sr6)
    return u_ij


def main():
    # Triclinic cell with non-orthogonal vectors (shear): ~60 degrees between a and b in the XY plane
    H = np.array([
        [10.0, 5.0, 0.0],
        [0.0, 8.66, 0.0],
        [0.0, 0.0, 10.0]
    ])

    p1 = np.array([0.0, 0.0, 0.0])
    # Far away in X (9.5) but a close image because of the tilted periodicity
    p2 = np.array([9.5, 0.5, 0.0])

    energy = lj_general_triclinic(p1, p2, H, 1.0, 1.0, 2.5)
    print("Cell matrix H:\n", H)
    print(f"LJ energy: {energy:.4f}")

    # Strongly sheared cell: fractional rounding alone misses the nearest image
    H2 = np.array([[10.0, 9.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 10.0]])
    dr = np.array([3.9, -1.1, 0.0])
    s = np.linalg.solve(H2, dr); naive = H2 @ (s - np.rint(s))
    best = nearest_image(dr, H2)
    print(f"Sheared cell: |dr| from rounding = {np.linalg.norm(naive):.4f}, true minimum image = {np.linalg.norm(best):.4f}")


if __name__ == "__main__":
    main()
