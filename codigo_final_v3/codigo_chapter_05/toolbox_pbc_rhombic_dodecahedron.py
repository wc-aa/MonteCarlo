#!/usr/bin/env python3
"""
Toolbox (Section 5.3.5): Lennard-Jones energy under periodic boundary conditions in a
rhombic dodecahedron cell (Wigner-Seitz cell of the FCC lattice), the most
volume-efficient geometry for short-range isotropic potentials.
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


def lj_rhombic_dodecahedron(r_i, r_j, L_param, sigma, epsilon, r_cut):
    """
    LJ interaction in a rhombic dodecahedron (RD), defined by the FCC primitive vectors.
    L_param is the side of the cube of the conventional cell (lattice parameter a).

    Cell vectors (matrix H):
    a = (0.5 L, 0.5 L, 0), b = (0, 0.5 L, 0.5 L), c = (0.5 L, 0, 0.5 L)
    """
    # 1. Cell matrix (columns are the vectors)
    half_L = 0.5 * L_param
    box_matrix = np.array([
        [half_L, 0.0,    half_L],
        [half_L, half_L, 0.0   ],
        [0.0,    half_L, half_L]
    ])

    # Inverse, to transform to fractional coordinates
    inv_box_matrix = np.linalg.inv(box_matrix)

    # 2. Raw Cartesian distance vector
    r_vec = r_j - r_i

    # 3. Minimum image: rounding in fractional coordinates, checked against the
    #    neighboring images (rounding alone is not always the nearest image in this oblique cell)
    r_vec_mic = nearest_image(r_vec, box_matrix, inv_box_matrix)

    # 4. Squared distance
    r2 = np.dot(r_vec_mic, r_vec_mic)

    # 5. Potential
    if r2 > r_cut**2:
        return 0.0

    sr2 = (sigma**2) / r2
    sr6 = sr2 * sr2 * sr2
    u_ij = 4.0 * epsilon * (sr6**2 - sr6)
    return u_ij


def main():
    # Lattice parameter L = 10; the cell vectors have length L/sqrt(2) ~ 7.07
    L = 10.0
    p1 = np.array([0.0, 0.0, 0.0])
    # (5.1, 5.1, 0.0) is very close to the lattice vector a = (5, 5, 0):
    # the expected MIC vector is (0.1, 0.1, 0), distance ~0.14 -> strong overlap repulsion
    p2 = np.array([5.1, 5.1, 0.0])

    u_val = lj_rhombic_dodecahedron(p1, p2, L, 1.0, 1.0, 2.5)
    print(f"Energy in the RD cell: {u_val:.4e}")

    # Why the neighbor-image check is needed: fractional rounding alone can miss the nearest image
    h = 0.5 * L
    H = np.array([[h, 0.0, h], [h, h, 0.0], [0.0, h, h]])
    dr = np.array([5.1, -4.9, -4.9])
    s = np.linalg.solve(H, dr)
    naive = H @ (s - np.rint(s))
    print(f"|dr| from rounding only = {np.linalg.norm(naive):.4f}, true minimum image = {np.linalg.norm(nearest_image(dr, H)):.4f}")


if __name__ == "__main__":
    main()
