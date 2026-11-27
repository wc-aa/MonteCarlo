#!/usr/bin/env python3
"""
Toolbox (Section 5.5.4): Elastic energy density of a mechanical metamaterial unit cell
(2D spring network) under an affine deformation of the periodic box: PBC used not
as an approximation of an infinite system but as the definition of a designed periodic structure.
"""
import numpy as np


def lattice_energy_pbc(nodes, connectivity, box_matrix, k_spring, l0):
    """
    Elastic energy density of a metamaterial unit cell under PBC.

    nodes        : array (N, 2) node positions in the unit cell
    connectivity : list of tuples (i, j, image_shift); image_shift indicates whether
                   the bond crosses the periodic boundary, e.g., (0, 1, [1, 0])
                   connects node 0 with the image of node 1 in +x
    box_matrix   : array (2, 2) cell matrix (vectors a, b)
    k_spring     : spring constant
    l0           : rest length of the springs
    Returns the total energy per unit area.
    """
    total_energy = 0.0

    for (i, j, shift) in connectivity:
        r_i = nodes[i]

        # Position of node j plus the periodic shift: r_j_virtual = r_j + n_x a + n_y b
        shift_vec = np.dot(box_matrix.T, np.array(shift))
        r_j_virtual = nodes[j] + shift_vec

        dr_vec = r_j_virtual - r_i
        dist = np.linalg.norm(dr_vec)

        # Harmonic energy: 0.5 k (r - l0)^2
        e_bond = 0.5 * k_spring * (dist - l0)**2
        total_energy += e_bond

    # Cell area (2D determinant)
    area = np.abs(np.linalg.det(box_matrix))
    return total_energy / area


def main():
    L = 1.0
    box_0 = np.array([[L, 0.0], [0.0, L * np.sqrt(3) / 2]])  # rectangular/hexagonal cell

    # Nodes in fractional coordinates relative to the box
    nodes_frac = np.array([[0.0, 0.0], [0.5, 0.5]])
    nodes_0 = np.dot(nodes_frac, box_0)

    # Bonds forming the infinite triangular network (i, j, [shift_x, shift_y])
    bonds = [
        (0, 1, [0, 0]),    # internal
        (0, 1, [-1, 0]),   # crosses to the left
        (0, 1, [0, -1]),   # crosses downward
        (0, 1, [-1, -1]),  # crosses diagonally
    ]

    # Deform the BOX, not the nodes (affine approximation): simple shear
    deformation_gradient = np.array([[1.0, 0.2], [0.0, 1.0]])
    box_deformed = np.dot(deformation_gradient, box_0)
    nodes_deformed = np.dot(nodes_frac, box_deformed)

    k = 100.0
    rest_len = 0.6  # arbitrary length that creates a pre-tension
    u_dens_ref = lattice_energy_pbc(nodes_0, bonds, box_0, k, rest_len)
    u_dens_deformed = lattice_energy_pbc(nodes_deformed, bonds, box_deformed, k, rest_len)

    print(f"Deformed box matrix:\n{box_deformed}")
    print(f"Elastic energy density (undeformed): {u_dens_ref:.4f}")
    print(f"Elastic energy density (deformed):   {u_dens_deformed:.4f}")

    assert u_dens_deformed != u_dens_ref, "The shear must change the elastic energy density"
    print("OK: deforming the periodic box changes the elastic energy of the metamaterial.")


if __name__ == "__main__":
    main()
