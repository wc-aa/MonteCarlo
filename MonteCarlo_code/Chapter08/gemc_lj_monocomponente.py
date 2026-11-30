"""
gemc_lj_monocomponente.py
=========================
Gibbs-ensemble Monte Carlo (GEMC) simulation of a pure, single-component
Lennard-Jones fluid.

Main references:
  Panagiotopoulos, A.Z. (1987) Mol. Phys. 61, 813–826.
  Frenkel & Smit (2002) Understanding Molecular Simulation, 2nd ed.

Units: reduced (sigma=1, epsilon=1, k_B=1).

Usage
-----
  python gemc_lj_monocomponente.py

Output
------
  gemc_results.csv  — columns: cycle, N1, N2, rho1, rho2, V1, V2, U1, U2

Authors: Alberto G. Albesa & Carlos Wexler
"""

import numpy as np
from pathlib import Path

# ─── Simulation parameters ───────────────────────────────────────────────────────
N_TOTAL     = 512          # Total number of particles
T_STAR      = 1.0          # Reduced temperature
RC          = 2.5          # Reduced cutoff radius
N_EQUIL     = 200_000      # Equilibration cycles
N_PROD      = 500_000      # Production cycles
FREQ_SAMPLE = 500          # Sampling interval (cycles)
FRAC_DISP   = 0.75         # Fraction of displacement moves
FRAC_VOL    = 0.02         # Fraction of volume moves
# The rest (1 - FRAC_DISP - FRAC_VOL) are particle transfers
DELTA_R_MAX = 0.15         # Maximum displacement
DELTA_V_MAX = 100.0        # Maximum volume change (reduced)
RHO_LIQ_0   = 0.65        # Initial density of the liquid box
RHO_VAP_0   = 0.04        # Initial density of the vapor box
SEED        = 42


# ─── Energy functions ───────────────────────────────────────────────────────

def lj_pair(r2: float, rc2: float) -> float:
    """LJ energy of a pair at squared distance r2 with cutoff rc2."""
    if r2 >= rc2:
        return 0.0
    inv_r2 = 1.0 / r2
    inv_r6 = inv_r2 ** 3
    return 4.0 * (inv_r6 ** 2 - inv_r6)


def total_energy(pos: np.ndarray, L: float, rc: float) -> float:
    """Total potential energy of a cubic box with PBC."""
    n = len(pos)
    rc2 = rc * rc
    energy = 0.0
    for i in range(n - 1):
        rij = pos[i] - pos[i+1:]
        rij -= L * np.round(rij / L)
        r2 = np.einsum('ij,ij->i', rij, rij)
        mask = r2 < rc2
        if np.any(mask):
            r2m = r2[mask]
            inv_r6 = (1.0 / r2m) ** 3
            energy += np.sum(4.0 * (inv_r6**2 - inv_r6))
    return energy


def particle_energy(pos: np.ndarray, idx: int, L: float, rc: float) -> float:
    """Interaction energy of particle idx with all the others."""
    n = len(pos)
    rc2 = rc * rc
    rij = pos[idx] - np.delete(pos, idx, axis=0)
    rij -= L * np.round(rij / L)
    r2 = np.einsum('ij,ij->i', rij, rij)
    mask = r2 < rc2
    if not np.any(mask):
        return 0.0
    r2m = r2[mask]
    inv_r6 = (1.0 / r2m) ** 3
    return np.sum(4.0 * (inv_r6**2 - inv_r6))


# ─── Tail corrections ───────────────────────────────────────────────────────

def tail_corrections(n: int, rho: float, rc: float):
    """
    Analytic long-range corrections to the energy and the pressure.

    Parameters
    ----------
    n   : number of particles in the box
    rho : reduced density
    rc  : reduced cutoff radius

    Returns
    -------
    (u_tail, p_tail) in reduced units
    Equations (eq:utail) and (eq:ptail) of the chapter.
    """
    sr3 = (1.0 / rc) ** 3
    sr9 = sr3 ** 3
    u_tail = (8.0 / 3.0) * np.pi * rho * n * (sr9 / 3.0 - sr3)
    p_tail = (16.0 / 3.0) * np.pi * rho**2 * (2.0 * sr9 / 3.0 - sr3)
    return u_tail, p_tail


# ─── FCC lattice initialization ───────────────────────────────────────────

def fcc_lattice(n: int, L: float) -> np.ndarray:
    """FCC lattice positions filling a cubic box of side L."""
    base = np.array([[0.0, 0.0, 0.0],
                     [0.5, 0.5, 0.0],
                     [0.5, 0.0, 0.5],
                     [0.0, 0.5, 0.5]])
    sites = []
    n_cell = int(np.ceil((n / 4) ** (1/3)))
    a = L / n_cell
    for ix in range(n_cell):
        for iy in range(n_cell):
            for iz in range(n_cell):
                for b in base:
                    sites.append([(ix + b[0]) * a,
                                  (iy + b[1]) * a,
                                  (iz + b[2]) * a])
    pos = np.array(sites[:n])
    pos -= L * np.floor(pos / L)       # apply PBC
    return pos


# ─── MC moves ─────────────────────────────────────────────────────────────

def move_displacement(pos: np.ndarray, L: float, rc: float,
                      beta: float, delta_r: float) -> tuple:
    """
    Metropolis displacement of a random particle.
    Returns (new_pos, accepted).
    """
    n = len(pos)
    i = np.random.randint(n)
    e_old = particle_energy(pos, i, L, rc)
    new_pos = pos.copy()
    new_pos[i] += (np.random.uniform(-1, 1, 3) * delta_r)
    new_pos[i] -= L * np.floor(new_pos[i] / L)
    e_new = particle_energy(new_pos, i, L, rc)
    delta_u = e_new - e_old
    if np.random.uniform() < min(1.0, np.exp(-beta * delta_u)):
        return new_pos, True
    return pos, False


def move_volume(pos1: np.ndarray, pos2: np.ndarray,
                V1: float, V2: float, V_total: float,
                rc: float, beta: float, delta_v: float,
                u1: float, u2: float) -> tuple:
    """
    Volume exchange between the two boxes at constant V1+V2.
    Eq. (eq:acc_volume) of the chapter.

    Returns (pos1_new, pos2_new, V1_new, V2_new, u1_new, u2_new, accepted).
    """
    N1, N2 = len(pos1), len(pos2)
    dv = (np.random.uniform() - 0.5) * 2 * delta_v
    V1_new = V1 + dv
    V2_new = V2 - dv
    if V1_new <= 0 or V2_new <= 0:
        return pos1, pos2, V1, V2, u1, u2, False

    L1_new = V1_new ** (1/3)
    L2_new = V2_new ** (1/3)
    L1_old = V1 ** (1/3)
    L2_old = V2 ** (1/3)

    # Rescale coordinates
    pos1_new = pos1 * (L1_new / L1_old)
    pos2_new = pos2 * (L2_new / L2_old)

    # New energies
    u1_new = total_energy(pos1_new, L1_new, rc)
    u2_new = total_energy(pos2_new, L2_new, rc)

    # Tail corrections (new densities)
    rho1_new = N1 / V1_new
    rho2_new = N2 / V2_new
    ut1_new, _ = tail_corrections(N1, rho1_new, rc)
    ut2_new, _ = tail_corrections(N2, rho2_new, rc)
    rho1_old = N1 / V1
    rho2_old = N2 / V2
    ut1_old, _ = tail_corrections(N1, rho1_old, rc)
    ut2_old, _ = tail_corrections(N2, rho2_old, rc)

    delta_u = (u1_new + ut1_new + u2_new + ut2_new) - (u1 + ut1_old + u2 + ut2_old)
    log_factor = (N1 * np.log(V1_new / V1) + N2 * np.log(V2_new / V2))
    arg = np.exp(-beta * delta_u + log_factor)

    if np.random.uniform() < min(1.0, arg):
        return pos1_new, pos2_new, V1_new, V2_new, u1_new, u2_new, True
    return pos1, pos2, V1, V2, u1, u2, False


def move_transfer(pos_orig: np.ndarray, pos_dest: np.ndarray,
                  V_orig: float, V_dest: float,
                  rc: float, beta: float) -> tuple:
    """
    Transfer of one particle from the source box to the destination box.
    Eq. (eq:acc_transfer) of the chapter — asymmetric factor N_orig*V_dest/((N_dest+1)*V_orig).

    Returns (pos_orig_new, pos_dest_new, accepted).
    """
    N_orig = len(pos_orig)
    N_dest = len(pos_dest)
    if N_orig < 2:
        return pos_orig, pos_dest, False

    L_orig = V_orig ** (1/3)
    L_dest = V_dest ** (1/3)

    # Pick a particle and compute its removal energy
    i = np.random.randint(N_orig)
    delta_u_orig = -particle_energy(pos_orig, i, L_orig, rc)

    # Random insertion position in the destination box
    trial = np.random.uniform(0.0, L_dest, 3)
    pos_dest_trial = np.vstack([pos_dest, trial])
    delta_u_dest = particle_energy(pos_dest_trial, N_dest, L_dest, rc)

    delta_u = delta_u_orig + delta_u_dest
    factor = (N_orig * V_dest) / ((N_dest + 1) * V_orig)
    arg = factor * np.exp(-beta * delta_u)

    if np.random.uniform() < min(1.0, arg):
        pos_orig_new = np.delete(pos_orig, i, axis=0)
        return pos_orig_new, pos_dest_trial, True
    return pos_orig, pos_dest, False


# ─── Main GEMC loop ───────────────────────────────────────────────────────

def run_gemc(T_star: float = T_STAR,
             N_total: int = N_TOTAL,
             rho_liq0: float = RHO_LIQ_0,
             rho_vap0: float = RHO_VAP_0,
             rc: float = RC,
             n_equil: int = N_EQUIL,
             n_prod: int = N_PROD,
             freq_sample: int = FREQ_SAMPLE,
             delta_r: float = DELTA_R_MAX,
             delta_v: float = DELTA_V_MAX,
             seed: int = SEED,
             frac_disp: float = FRAC_DISP,
             frac_vol: float = FRAC_VOL) -> dict:
    """
    Run a full GEMC simulation of the single-component LJ fluid.

    Parameters
    ----------
    T_star    : reduced temperature k_B T / epsilon
    N_total   : total number of particles (split between the two boxes)
    rho_liq0, rho_vap0 : initial reduced densities
    frac_disp : fraction of displacement moves (default 0.75)
    frac_vol  : fraction of volume-exchange moves (default 0.02)
                The rest (1 - frac_disp - frac_vol) are transfers.

    Returns
    -------
    dict of lists: cycle, N1, N2, rho1, rho2, V1, V2, U1, U2
    """
    np.random.seed(seed)
    beta = 1.0 / T_star

    # Initial split of the particles
    N1 = N_total * 3 // 4     # more particles in the liquid box
    N2 = N_total - N1

    V1 = N1 / rho_liq0
    V2 = N2 / rho_vap0
    V_total = V1 + V2
    L1, L2 = V1 ** (1/3), V2 ** (1/3)

    pos1 = fcc_lattice(N1, L1)
    pos2 = fcc_lattice(N2, L2)

    u1 = total_energy(pos1, L1, rc)
    u2 = total_energy(pos2, L2, rc)

    # Output lists
    results = {'cycle': [], 'N1': [], 'N2': [],
               'rho1': [], 'rho2': [],
               'V1': [], 'V2': [], 'U1': [], 'U2': []}

    n_cycles = n_equil + n_prod
    print(f"  T* = {T_star:.3f} | N = {N_total} | rc* = {rc}")
    print(f"  Equilibration: {n_equil:,} cycles | Production: {n_prod:,} cycles")

    for cycle in range(1, n_cycles + 1):
        for _ in range(N_total):
            r = np.random.uniform()
            if r < frac_disp:
                # Displacement in a random box
                if np.random.uniform() < 0.5:
                    pos1, acc = move_displacement(pos1, L1, rc, beta, delta_r)
                else:
                    pos2, acc = move_displacement(pos2, L2, rc, beta, delta_r)
            elif r < frac_disp + frac_vol:
                # Volume exchange
                pos1, pos2, V1, V2, u1, u2, _ = move_volume(
                    pos1, pos2, V1, V2, V_total, rc, beta, delta_v, u1, u2)
                L1, L2 = V1 ** (1/3), V2 ** (1/3)
            else:
                # Particle transfer
                if np.random.uniform() < 0.5:
                    pos1, pos2, _ = move_transfer(pos1, pos2, V1, V2, rc, beta)
                else:
                    pos2, pos1, _ = move_transfer(pos2, pos1, V2, V1, rc, beta)
                N1, N2 = len(pos1), len(pos2)

        # Sampling (production only)
        if cycle > n_equil and cycle % freq_sample == 0:
            rho1 = N1 / V1
            rho2 = N2 / V2
            results['cycle'].append(cycle)
            results['N1'].append(N1)
            results['N2'].append(N2)
            results['rho1'].append(rho1)
            results['rho2'].append(rho2)
            results['V1'].append(V1)
            results['V2'].append(V2)
            results['U1'].append(u1)
            results['U2'].append(u2)

    return results


# ─── Block averaging ───────────────────────────────────────────

def block_average(data: np.ndarray, n_blocks: int = 10) -> tuple:
    """
    Mean and standard error from block averaging.

    Returns (mean, sem), where sem is the standard error of the mean.
    """
    n = len(data)
    block_size = n // n_blocks
    block_means = [np.mean(data[i*block_size:(i+1)*block_size])
                   for i in range(n_blocks)]
    return np.mean(block_means), np.std(block_means) / np.sqrt(n_blocks)


# ─── Entry point ───────────────────────────────────────────────────────────

if __name__ == '__main__':
    import csv

    print("=" * 60)
    print("  GEMC — single-component Lennard-Jones fluid")
    print("=" * 60)

    results = run_gemc()

    # Save CSV
    out_path = Path(__file__).parent / 'gemc_results.csv'
    with open(out_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=results.keys())
        writer.writeheader()
        for i in range(len(results['cycle'])):
            writer.writerow({k: results[k][i] for k in results})

    # Final averages
    rho1_arr = np.array(results['rho1'])
    rho2_arr = np.array(results['rho2'])
    rho_liq, err_liq = block_average(rho1_arr)
    rho_vap, err_vap = block_average(rho2_arr)

    print(f"\n  rho*_liq = {rho_liq:.4f} ± {err_liq:.4f}")
    print(f"  rho*_vap = {rho_vap:.4f} ± {err_vap:.4f}")
    print(f"\n  Results saved to: {out_path}")
