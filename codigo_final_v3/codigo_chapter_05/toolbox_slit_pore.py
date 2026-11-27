#!/usr/bin/env python3
"""
Toolbox (Section 5.4.6): Energy of particles confined in a slit pore:
periodic boundaries in the XY plane and walls in Z, either hard (neutral) or attractive
Lennard-Jones 9-3 walls, U_w(z) = eps_w [(2/15)(sigma_w/z)^9 - (sigma_w/z)^3] for each wall.
A typical geometry for adsorption, wetting, and layering studies.
(The original script had only hard walls, although the chapter describes both options.)
"""
import numpy as np


def energy_slit_pore(r_i, r_j, box_L, H_pore, sigma, epsilon, r_cut):
    """
    Interaction between two particles in a slit pore.

    Geometry: periodic in X and Y (box_L[0], box_L[1]); confined in Z
    (hard walls at z = 0 and z = H_pore).
    Returns the pair energy (np.inf if a particle is outside the pore).
    """
    # 1. Collision with the physical walls (hard walls in Z)
    if (r_i[2] < 0 or r_i[2] > H_pore) or (r_j[2] < 0 or r_j[2] > H_pore):
        return np.inf

    # 2. Distance vector
    dr = r_j - r_i

    # 3. Minimum image only in the periodic dimensions (X, Y)
    dr = dr.copy()
    dr[0] = dr[0] - box_L[0] * np.rint(dr[0] / box_L[0])
    dr[1] = dr[1] - box_L[1] * np.rint(dr[1] / box_L[1])
    # No minimum image in Z: the distance is the direct one.

    # 4. Squared distance
    r2 = np.dot(dr, dr)

    # 5. Pair potential (truncated LJ)
    if r2 > r_cut**2:
        return 0.0

    sr2 = (sigma**2) / r2
    sr6 = sr2 * sr2 * sr2
    u_pair = 4.0 * epsilon * (sr6**2 - sr6)

    # In real systems an explicit wall-particle potential is often added
    # (e.g., LJ 9-3 or repulsive WCA). Here the walls are neutral and hard.
    return u_pair


def wall_energy_93(z, H_pore, eps_w=1.0, sigma_w=1.0):
    """Energy of one particle with the two 9-3 walls at z = 0 and z = H_pore."""
    if z <= 0.0 or z >= H_pore:
        return np.inf
    u = 0.0
    for d in (z, H_pore - z):
        sr3 = (sigma_w / d)**3
        u += eps_w * ((2.0 / 15.0) * sr3**3 - sr3)
    return u


def main():
    L_xy = np.array([10.0, 10.0])
    H = 6.0
    sig = 1.0
    eps = 1.0
    rc = 2.5

    # Case A: separated in X (interaction through the lateral PBC)
    p1 = np.array([1.0, 5.0, 3.0])
    p2 = np.array([9.5, 5.0, 3.0])  # raw dx = 8.5, dx_pbc = -1.5
    u_a = energy_slit_pore(p1, p2, L_xy, H, sig, eps, rc)
    print(f"Energy, case A (lateral PBC): {u_a:.4f}")

    # Case B: separated in Z (no PBC)
    p3 = np.array([5.0, 5.0, 1.0])
    p4 = np.array([5.0, 5.0, 5.0])  # dz = 4.0 > rc (no interaction)
    u_b = energy_slit_pore(p3, p4, L_xy, H, sig, eps, rc)
    print(f"Energy, case B (direct Z):    {u_b:.4f}")

    # Case C: wall violation
    p_out = np.array([5.0, 5.0, 6.1])  # outside the pore
    u_c = energy_slit_pore(p3, p_out, L_xy, H, sig, eps, rc)
    print(f"Energy, case C (wall):        {u_c}")

    assert u_c == np.inf, "A particle outside the pore must give infinite energy"

    # Case D: attractive 9-3 walls; minimum at z_min = (2/5)^(1/6) sigma_w from each wall
    z_min = (0.4)**(1.0 / 6.0)
    print(f"Case D, 9-3 walls: U_w(z_min = {z_min:.4f}) = {wall_energy_93(z_min, H):.4f}, U_w(H/2) = {wall_energy_93(H / 2, H):.4f}")
    print("OK: the hard wall in Z rejects the violating configuration.")


if __name__ == "__main__":
    main()
