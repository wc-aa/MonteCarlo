#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Chapter 11: Reactive Monte Carlo (RxMC)
Section 11.3.6: Haber-Bosch ammonia synthesis (N2 + 3 H2 <=> 2 NH3)
(CORREGIDO v6: it said "Section 2.3", old numbering)
Demonstrates Shaw's null-particle formalism for reactions that change the
number of moles. It validates the multi-factor acceptance criterion by
comparing the simulated conversion with the exact analytic solution in the
ideal limit.

Corrected version (v6). In the original version the acceptance carried the factor
(N_X+1)(N_X+2) in the denominator (and its inverse in the reverse reaction), as if X were
a chemical species with its own factorial N_X!, and the "analytic solution" carried the same
factorial (16+2ξ)!: the validation was circular and the sampling did not correspond to the
real chemistry. Once the selection probabilities of the slots and the weight of the labeled
states are counted, the X factors cancel; the correct acceptance is
  forward:  K · N_N2 N_H2 (N_H2−1)(N_H2−2) / [(N_NH3+1)(N_NH3+2)] · exp(−βΔU)
  reverse:  (1/K) · N_NH3 (N_NH3−1) / [(N_N2+1)(N_H2+1)(N_H2+2)(N_H2+3)] · exp(−βΔU)
and the exact distribution of ξ in the ideal limit is K^ξ / [N_N2! N_H2! N_NH3!] (no N_X!).
The volume factor is absorbed into K (the script's dimensionless Kc).
"""

import os
import sys
import math
import numpy as np
import matplotlib.pyplot as plt

def init_system(N_tot, rho):
    """
    Initialize the positions of N_tot particles in a cubic box of density rho.
    Assign the initial identities:
    - 0: N2
    - 1: H2
    - 2: NH3
    - 3: X (null particle)
    Stoichiometric initial composition: 16 N2, 48 H2, 0 NH3, 16 X.
    """
    L = (N_tot / rho) ** (1.0 / 3.0)
    pos = np.random.rand(N_tot, 3) * L
    
    types = np.zeros(N_tot, dtype=int)
    # Type assignment
    types[0:16] = 0   # 16 N2
    types[16:64] = 1  # 48 H2
    types[64:64] = 2  # 0 NH3 (initially empty)
    types[64:80] = 3  # 16 X
    
    return pos, types, L

def compute_pair_energy(pos, types, i, target_type, L, sigma_table, epsilon_table):
    """
    Compute the interaction energy of particle i (assuming it is of type target_type)
    with all the other particles in the box.
    If target_type or types[j] is 3 (null particle), the interaction is zero.
    """
    N = len(pos)
    if N <= 1 or target_type == 3:
        return 0.0
        
    dr = pos[i] - pos
    dr = dr - L * np.round(dr / L)
    r2 = np.sum(dr**2, axis=1)
    
    r2[i] = np.inf
    
    r_cut = L / 2.0
    mask = r2 < r_cut**2
    if not np.any(mask):
        return 0.0
        
    r2_masked = r2[mask]
    types_masked = types[mask]
    
    # Cross parameters
    sig = sigma_table[target_type, types_masked]
    eps = epsilon_table[target_type, types_masked]
    
    # Compute LJ safely (null particles give sig=0)
    # A mask avoids divisions by zero for null particles
    active_mask = sig > 0
    if not np.any(active_mask):
        return 0.0
        
    sig_act = sig[active_mask]
    eps_act = eps[active_mask]
    r2_act = r2_masked[active_mask]
    
    s_r6 = (sig_act**2 / r2_act)**3
    energy = np.sum(4.0 * eps_act * (s_r6**2 - s_r6))
    
    return energy

def compute_subset_energy(pos, types, subset_indices, target_types, L, sigma_table, epsilon_table):
    """
    Compute the total interaction energy of a subset of particles with the rest
    of the system and among themselves, temporarily assigning them target_types.
    """
    # Save the original types
    original_types = types[subset_indices].copy()
    types[subset_indices] = target_types
    
    total_energy = 0.0
    # Add the individual energies
    for idx in subset_indices:
        total_energy += compute_pair_energy(pos, types, idx, types[idx], L, sigma_table, epsilon_table)
        
    # Subtract the pairs double-counted inside the subset
    n_sub = len(subset_indices)
    for a in range(n_sub):
        for b in range(a + 1, n_sub):
            i = subset_indices[a]
            j = subset_indices[b]
            
            # If either one is a null particle, there is no interaction
            if types[i] == 3 or types[j] == 3:
                continue
                
            dr = pos[i] - pos[j]
            dr = dr - L * np.round(dr / L)
            r2 = np.sum(dr**2)
            
            r_cut = L / 2.0
            if r2 < r_cut**2:
                sig = sigma_table[types[i], types[j]]
                eps = epsilon_table[types[i], types[j]]
                if sig > 0:
                    s_r6 = (sig**2 / r2)**3
                    u_ij = 4.0 * eps * (s_r6**2 - s_r6)
                    total_energy -= u_ij
                    
    # Restore the original types
    types[subset_indices] = original_types
    return total_energy

def attempt_displacement(pos, types, L, beta, max_dr, sigma_table, epsilon_table):
    """
    Attempt a classical Metropolis displacement of a randomly chosen particle.
    """
    N = len(pos)
    i = np.random.randint(0, N)
    
    # A null particle does not interact, so the move is always accepted
    if types[i] == 3:
        pos[i] += (np.random.rand(3) - 0.5) * max_dr
        pos[i] = np.mod(pos[i], L)
        return 1
        
    e_old = compute_pair_energy(pos, types, i, types[i], L, sigma_table, epsilon_table)
    
    old_pos = pos[i].copy()
    pos[i] += (np.random.rand(3) - 0.5) * max_dr
    pos[i] = np.mod(pos[i], L)
    
    e_new = compute_pair_energy(pos, types, i, types[i], L, sigma_table, epsilon_table)
    
    dE = e_new - e_old
    if dE <= 0.0 or np.random.rand() < np.exp(-beta * dE):
        return 1
    else:
        pos[i] = old_pos
        return 0

def attempt_reaction(pos, types, L, beta, Kc, sigma_table, epsilon_table):
    """
    Attempt a stochastic reaction move:
    N2 + 3 H2 <=> 2 NH3 + 2 X
    Types: 0 (N2), 1 (H2), 2 (NH3), 3 (X)
    """
    idx_N2 = np.where(types == 0)[0]
    idx_H2 = np.where(types == 1)[0]
    idx_NH3 = np.where(types == 2)[0]
    idx_X = np.where(types == 3)[0]
    
    N_N2 = len(idx_N2)
    N_H2 = len(idx_H2)
    N_NH3 = len(idx_NH3)
    N_X = len(idx_X)
    
    # 50% probability for the forward (synthesis) or reverse direction
    direction = np.random.choice(["direct", "reverse"])
    
    if direction == "direct":
        # N2 + 3 H2 -> 2 NH3 + 2 X
        if N_N2 < 1 or N_H2 < 3:
            return 0
            
        # Pick reactants at random
        i_N2 = np.random.choice(idx_N2)
        i_H2 = np.random.choice(idx_H2, size=3, replace=False)
        subset_indices = [i_N2, i_H2[0], i_H2[1], i_H2[2]]
        
        # Compute energies
        old_types = [0, 1, 1, 1]
        new_types = [2, 2, 3, 3]
        
        U_old = compute_subset_energy(pos, types, subset_indices, old_types, L, sigma_table, epsilon_table)
        U_new = compute_subset_energy(pos, types, subset_indices, new_types, L, sigma_table, epsilon_table)
        dU = U_new - U_old
        
        # Stochastic acceptance factor for Haber-Bosch with null particles
        # CORREGIDO: no X factors (see docstring)
        factor_estocastico = (N_N2 * N_H2 * (N_H2 - 1) * (N_H2 - 2)) / \
                             ((N_NH3 + 1) * (N_NH3 + 2))
        prob = Kc * factor_estocastico * np.exp(-beta * dU)
        
        if np.random.rand() < prob:
            types[subset_indices] = new_types
            return 1
            
    else:
        # 2 NH3 + 2 X -> N2 + 3 H2
        if N_NH3 < 2 or N_X < 2:
            return 0
            
        # Pick products at random
        i_NH3 = np.random.choice(idx_NH3, size=2, replace=False)
        i_X = np.random.choice(idx_X, size=2, replace=False)
        subset_indices = [i_NH3[0], i_NH3[1], i_X[0], i_X[1]]
        
        # Compute energies
        old_types = [2, 2, 3, 3]
        new_types = [0, 1, 1, 1]
        
        U_old = compute_subset_energy(pos, types, subset_indices, old_types, L, sigma_table, epsilon_table)
        U_new = compute_subset_energy(pos, types, subset_indices, new_types, L, sigma_table, epsilon_table)
        dU = U_new - U_old
        
        # Stochastic acceptance factor (reverse)
        # CORREGIDO: no X factors (see docstring)
        factor_estocastico = (N_NH3 * (N_NH3 - 1)) / \
                             ((N_N2 + 1) * (N_H2 + 1) * (N_H2 + 2) * (N_H2 + 3))
        prob = (1.0 / Kc) * factor_estocastico * np.exp(-beta * dU)
        
        if np.random.rand() < prob:
            types[subset_indices] = new_types
            return 1
            
    return 0

def run_simulation(N_tot, rho, beta, Kc, n_steps, n_eq, trial_ratio, sigmas, epsilons):
    """
    Run a full simulation and collect the mean number of NH3 molecules.
    """
    pos, types, L = init_system(N_tot, rho)
    
    # Cross-parameter matrices
    sigma_table = np.zeros((4, 4))
    epsilon_table = np.zeros((4, 4))
    for i in range(4):
        for j in range(4):
            sigma_table[i, j] = 0.5 * (sigmas[i] + sigmas[j])
            epsilon_table[i, j] = np.sqrt(epsilons[i] * epsilons[j])
            
    # The null particle (type 3) has zero interactions
    for i in range(4):
        sigma_table[3, i] = 0.0
        sigma_table[i, 3] = 0.0
        epsilon_table[3, i] = 0.0
        epsilon_table[i, 3] = 0.0
        
    max_dr = 0.25 * sigmas[0] # Maximum displacement based on N2
    
    # Equilibration
    for step in range(n_eq):
        if np.random.rand() > trial_ratio:
            attempt_displacement(pos, types, L, beta, max_dr, sigma_table, epsilon_table)
        else:
            attempt_reaction(pos, types, L, beta, Kc, sigma_table, epsilon_table)
            
    # Production
    counts_NH3 = []
    for step in range(n_steps):
        if np.random.rand() > trial_ratio:
            attempt_displacement(pos, types, L, beta, max_dr, sigma_table, epsilon_table)
        else:
            attempt_reaction(pos, types, L, beta, Kc, sigma_table, epsilon_table)
            
        if step % 20 == 0:
            counts_NH3.append(np.sum(types == 2))
            
    return np.mean(counts_NH3)

def get_analytical_average(Kc):
    """
    Compute analytically the mean amount of NH3 in the ideal limit (no interactions)
    from the partition function of a finite closed system.
    N2_0 = 16, H2_0 = 48, NH3_0 = 0, X_0 = 16.
    """
    weights = []
    nh3_vals = []
    for xi in range(17): # xi runs from 0 to 16
        # Avoid negative factorials or divisions by zero
        w = (Kc ** xi) / (
            math.factorial(16 - xi) * 
            math.factorial(48 - 3 * xi) * 
            math.factorial(2 * xi)
        )   # CORREGIDO: no (16 + 2 xi)! for the null particles
        weights.append(w)
        nh3_vals.append(2 * xi)
        
    weights = np.array(weights)
    probs = weights / np.sum(weights)
    avg_nh3 = np.sum(np.array(nh3_vals) * probs)
    return avg_nh3

if __name__ == "__main__":
    # Make sure a non-GUI backend is used
    import matplotlib
    matplotlib.use('Agg')
    
    # Safe UTF-8 output on Windows
    if sys.platform.startswith('win'):
        import codecs
        sys.stdout = codecs.getwriter('utf-8')(sys.stdout.buffer, 'strict')
        
    # System parameters
    N_tot = 80
    rho = 0.005 # Low density to mimic the ideal limit (large box)
    beta = 1.0
    
    # Physical parameters (real Haber-Bosch sizes, but epsilon switched off for the ideal-gas validation)
    # N2 (0), H2 (1), NH3 (2), X (3)
    sigmas = [3.7, 2.7, 2.9, 0.0]
    epsilons = [0.0, 0.0, 0.0, 0.0] # Switched off for the ideal-gas validation
    
    # Kc values to scan (several orders of magnitude)
    Kcs = np.array([1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1])
    nh3_simulated = []
    nh3_analytical = []
    
    print("Starting the Haber-Bosch validation runs (ideal limit)...")
    for Kc in Kcs:
        nh3_sim = run_simulation(
            N_tot=N_tot, rho=rho, beta=beta, Kc=Kc,
            n_steps=12000, n_eq=3000, trial_ratio=0.4,
            sigmas=sigmas, epsilons=epsilons
        )
        nh3_simulated.append(nh3_sim)
        
        nh3_an = get_analytical_average(Kc)
        nh3_analytical.append(nh3_an)
        
        print(f"  Kc = {Kc:e} | NH3 (simulated): {nh3_sim:.4f} | NH3 (analytic): {nh3_an:.4f}")
        
    nh3_simulated = np.array(nh3_simulated)
    nh3_analytical = np.array(nh3_analytical)
    
    # Root-mean-square deviation in number of molecules
    rmsd = np.sqrt(np.mean((nh3_simulated - nh3_analytical)**2))
    
    print("-" * 50)
    print(f"Validation deviation (RMSD in N_NH3): {rmsd:.6f}")
    if rmsd < 1.0: # Tolerance: less than 1 molecule of mean difference
        print("OK: sanity check PASSED: the Shaw null-particle method works correctly.")
    else:
        print("ERROR: sanity check FAILED: the deviation exceeds the allowed limit (1.0).")
    print("-" * 50)
    
    # Generate and save the figure
    plt.figure(figsize=(7, 5))
    plt.semilogx(Kcs, nh3_analytical, 'k-', label='Analytic solution (ideal gas)', zorder=1)
    plt.scatter(Kcs, nh3_simulated, color='blue', marker='s', s=80, edgecolor='black', label='RxMC simulation + null particle', zorder=2)
    
    plt.xlabel(r"Concentration equilibrium constant, $K_c$", fontsize=12)
    plt.ylabel(r"Mean number of $NH_3$ molecules", fontsize=12)
    plt.title("Haber-Bosch synthesis in the reaction ensemble (Shaw)", fontsize=13)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend(fontsize=11)
    
    os.makedirs("../figuras", exist_ok=True)
    fig_path = "../figuras/fig_s2_ammonia.png"
    plt.savefig(fig_path, dpi=300, bbox_inches='tight')
    print(f"Figure saved to {fig_path}")
