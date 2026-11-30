#!/usr/bin/env python3
"""
Toolbox (Section 3.3.4): Grand canonical Monte Carlo (GCMC) of hard spheres and the insertion barrier.
Shows how the insertion acceptance drops at intermediate and high densities
because of the crowding of the excluded-volume cores.
"""

import math
import random


def check_insertion_overlap(positions, new_pos, L, sigma):
    sigma_sq = sigma * sigma
    for p in positions:
        dx = new_pos[0] - p[0]
        dy = new_pos[1] - p[1]
        dz = new_pos[2] - p[2]

        dx -= L * round(dx / L)
        dy -= L * round(dy / L)
        dz -= L * round(dz / L)

        if (dx*dx + dy*dy + dz*dz) < sigma_sq:
            return True
    return False


def simulate_gcmc_hard_spheres(z=1.5, L=5.0, sigma=1.0, n_steps=40000, seed=42):
    random.seed(seed)
    V = L**3
    positions = []

    ins_attempts = 0
    ins_success = 0
    del_attempts = 0
    del_success = 0

    N_samples = []

    for _ in range(n_steps):
        if random.random() < 0.5:
            # Insertion attempt
            ins_attempts += 1
            N = len(positions)
            r_trial = [random.uniform(0, L), random.uniform(0, L), random.uniform(0, L)]

            # Strict rule: reject immediately if there is an overlap
            if not check_insertion_overlap(positions, r_trial, L, sigma):
                p_acc = min(1.0, (z * V) / (N + 1))
                if random.random() < p_acc:
                    positions.append(r_trial)
                    ins_success += 1
        else:
            # Deletion attempt
            del_attempts += 1
            N = len(positions)
            if N > 0:
                p_acc = min(1.0, N / (z * V))
                if random.random() < p_acc:
                    idx_del = random.randrange(N)
                    positions.pop(idx_del)
                    del_success += 1

        N_samples.append(len(positions))

    prod = N_samples[len(N_samples) // 4:]
    N_mean = sum(prod) / len(prod)
    rho_mean = N_mean / V
    eta_mean = (math.pi / 6.0) * rho_mean * (sigma**3)
    ins_rate = ins_success / max(1, ins_attempts)

    return {
        "z": z,
        "V": V,
        "N_mean": N_mean,
        "rho_mean": rho_mean,
        "eta_mean": eta_mean,
        "insertion_acceptance_rate": ins_rate,
    }


def main():
    res = simulate_gcmc_hard_spheres(z=0.8, L=4.5, sigma=1.0, n_steps=25000)
    print("GCMC of hard spheres (dilute/moderate gas):")
    print(f"  Activity z = {res['z']} | volume V = {res['V']:.1f}")
    print(f"  <N> = {res['N_mean']:.2f} | density rho* = {res['rho_mean']:.4f}")
    print(f"  Packing fraction eta = {res['eta_mean']:.4f}")
    print(f"  Insertion acceptance = {res['insertion_acceptance_rate']:.2%}")
    assert res["N_mean"] > 0, "The system must fill with hard spheres"
    print("Hard-sphere GCMC test completed.")


if __name__ == "__main__":
    main()
