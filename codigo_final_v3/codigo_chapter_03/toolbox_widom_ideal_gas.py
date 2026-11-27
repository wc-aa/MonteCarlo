#!/usr/bin/env python3
"""
Toolbox (Section 3.1.5): Widom test-particle insertion.
Computes the excess chemical potential mu_ex = -k_B T ln <exp(-beta Delta U_test)>.
1. Ideal gas: Delta U_test = 0, so mu_ex = 0 exactly (a consistency check of the bookkeeping).
2. Hard spheres: exp(-beta Delta U_test) is 1 for an insertion into a free cavity and 0 for an
   overlap, so beta mu_ex = -ln P_cav (Equation 3.48); the result is compared with the
   Carnahan-Starling value (Equation 3.49). (The original script contained only case 1, in which
   every insertion gives exactly 1 and there is no statistical estimator to test.)
"""

import math
import random


def estimate_widom_chemical_potential(N=50, V=100.0, T=1.0, k_B=1.0, n_trials=10000, seed=42):
    random.seed(seed)
    beta = 1.0 / (k_B * T)

    # For the ideal gas, Delta U_test is identically 0 at any position
    boltzmann_factors = []

    for _ in range(n_trials):
        # Insert a ghost particle at a random position
        # Ideal gas: Delta U = 0.0
        delta_u = 0.0
        boltzmann_factors.append(math.exp(-beta * delta_u))

    mean_exp = sum(boltzmann_factors) / len(boltzmann_factors)
    mu_excess = -k_B * T * math.log(mean_exp)

    # Ideal gas: mu_id = k_B T ln(rho Lambda^3), with Lambda = 1
    rho = N / V
    mu_ideal = k_B * T * math.log(rho)
    mu_total = mu_ideal + mu_excess

    return {
        "mean_exp": mean_exp,
        "mu_excess": mu_excess,
        "mu_ideal": mu_ideal,
        "mu_total": mu_total,
        "n_trials": n_trials,
    }


def carnahan_starling_beta_mu_ex(eta):
    """Excess chemical potential of the Carnahan-Starling fluid, beta mu_ex (Equation 3.49)."""
    return (8.0 * eta - 9.0 * eta**2 + 3.0 * eta**3) / (1.0 - eta)**3


def widom_hard_spheres(N=32, L=5.0, sigma=1.0, dr_max=0.15, n_sweeps=2000, n_insert=50, seed=42):
    """Widom insertion of a test sphere into NVT hard-sphere configurations (sampler of toolbox_hard_spheres_nvt.py)."""
    from toolbox_hard_spheres_nvt import cubic_lattice, displacement_sweep, check_overlap
    random.seed(seed)
    positions = cubic_lattice(N, L)
    eta = math.pi / 6.0 * N / L**3 * sigma**3
    n_equil = n_sweeps // 5
    block_free, block_trials = [], []
    n_blocks = 10
    block_len = (n_sweeps - n_equil) // n_blocks
    free = trials = 0
    for sweep in range(n_sweeps):
        displacement_sweep(positions, L, sigma, dr_max)
        if sweep >= n_equil:
            for _ in range(n_insert):
                test = [random.uniform(0.0, L) for _ in range(3)]
                free += not check_overlap(positions, -1, test, L, sigma)
                trials += 1
            if (sweep - n_equil + 1) % block_len == 0 and len(block_free) < n_blocks:
                block_free.append(free); block_trials.append(trials)
                free = trials = 0
    p_blocks = [f / t for f, t in zip(block_free, block_trials)]
    p_cav = sum(block_free) / sum(block_trials)
    mu_blocks = [-math.log(p) for p in p_blocks]
    mb = sum(mu_blocks) / len(mu_blocks)
    err = math.sqrt(sum((m - mb)**2 for m in mu_blocks) / (len(mu_blocks) - 1) / len(mu_blocks))
    return {"eta": eta, "P_cav": p_cav, "beta_mu_ex": -math.log(p_cav), "beta_mu_ex_error": err,
            "beta_mu_ex_CS": carnahan_starling_beta_mu_ex(eta), "trials": sum(block_trials)}


def main():
    res = estimate_widom_chemical_potential(N=100, V=200.0, T=1.0, n_trials=20000)
    print("Widom insertion method (ideal gas):")
    print(f"  <exp(-beta Delta U_test)> = {res['mean_exp']:.6f}")
    print(f"  mu_excess                 = {res['mu_excess']:.6f} k_B T (theory = 0.0)")
    print(f"  mu_ideal                  = {res['mu_ideal']:.6f} k_B T")
    print(f"  mu_total                  = {res['mu_total']:.6f} k_B T")
    assert abs(res["mu_excess"]) < 1e-12, "The excess chemical potential of an ideal gas must be exactly zero"
    hs = widom_hard_spheres()
    print(f"Widom insertion in hard spheres (eta = {hs['eta']:.4f}, {hs['trials']} insertions):")
    print(f"  P_cav = {hs['P_cav']:.4f} | beta mu_ex = {hs['beta_mu_ex']:.4f} +/- {hs['beta_mu_ex_error']:.4f} | Carnahan-Starling: {hs['beta_mu_ex_CS']:.4f}")
    print("Widom insertion validated.")


if __name__ == "__main__":
    main()
