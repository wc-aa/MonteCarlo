#!/usr/bin/env python3
"""
Toolbox (Section 5.4.3): Energy of a pair of Lennard-Jones particles confined in a spherical
cavity (spherical boundary conditions, SBC), without periodic boundaries,
with a hard or a soft (harmonic) wall.
"""
import numpy as np


def energy_spherical_cavity(r1, r2, R_cavity, sigma, epsilon, wall_type='hard', k_soft=50.0):
    """
    Energy of a pair of LJ particles confined in a spherical cavity.

    r1, r2     : arrays (3,) particle positions
    R_cavity   : radius of the spherical boundary
    sigma, eps : Lennard-Jones parameters
    wall_type  : 'hard' (infinite wall) or 'soft' (harmonic potential)
    k_soft     : force constant of the soft wall (epsilon/sigma^2)
    Returns the total energy (LJ + wall); np.inf if the hard wall is violated.
    """
    # 1. Distances to the center of the cavity (origin)
    d1 = np.linalg.norm(r1)
    d2 = np.linalg.norm(r2)

    # 2. Interaction with the boundary
    E_wall = 0.0

    if wall_type == 'hard':
        # In Monte Carlo, a particle outside the cavity makes the configuration impossible
        # (infinite energy -> zero probability)
        if d1 > R_cavity or d2 > R_cavity:
            return np.inf

    elif wall_type == 'soft':
        # Harmonic penalty beyond the radius: V = 0.5 k (r - R)^2
        if d1 > R_cavity:
            E_wall += 0.5 * k_soft * (d1 - R_cavity)**2
        if d2 > R_cavity:
            E_wall += 0.5 * k_soft * (d2 - R_cavity)**2

    # 3. Pair interaction (Lennard-Jones).
    # With SBC there is no minimum image: the distance is the direct Euclidean one.
    r12_vec = r1 - r2
    r12_sq = np.dot(r12_vec, r12_vec)

    if r12_sq < 1e-6:
        return np.inf

    sr2 = (sigma**2) / r12_sq
    sr6 = sr2 * sr2 * sr2
    E_pair = 4.0 * epsilon * (sr6**2 - sr6)

    return E_pair + E_wall


def main():
    R_s = 5.0
    p1 = np.array([1.0, 0.0, 0.0])  # inside
    p2 = np.array([4.9, 0.0, 0.0])  # at the boundary (p1-p2 distance = 3.9)
    p3 = np.array([5.2, 0.0, 0.0])  # outside

    E_in = energy_spherical_cavity(p1, p2, R_s, 1.0, 1.0, wall_type='hard')
    print(f"Valid configuration (hard wall):    E = {E_in:.4f}")

    E_out_hard = energy_spherical_cavity(p1, p3, R_s, 1.0, 1.0, wall_type='hard')
    print(f"Violating configuration (hard wall): E = {E_out_hard}")

    E_out_soft = energy_spherical_cavity(p1, p3, R_s, 1.0, 1.0, wall_type='soft')
    print(f"Penalized configuration (soft wall): E = {E_out_soft:.4f}")

    assert E_out_hard == np.inf, "A particle outside the hard cavity must give infinite energy"
    assert np.isfinite(E_out_soft), "The soft wall must give a finite (harmonic) penalty"
    print("OK: the hard wall rejects (E = inf) and the soft wall penalizes (finite E).")


if __name__ == "__main__":
    main()
