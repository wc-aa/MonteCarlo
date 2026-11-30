"""
Rejection-Free BKL Simulation of the Ziff-Gulari-Barshad (ZGB) Catalysis Model
This script simulates the CO + O -> CO2 reaction on a 2D catalyst surface.
It demonstrates the active reactive window and catalytic poisoning (first-order transition).

CORREGIDO (v6): the run used the unseeded global NumPy generator, so it was not
reproducible; run_zgb_bkl now takes a seed and uses its own Generator.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def get_neighbors(site, L):
    """
    Returns 4 neighbors with PBC.
    """
    row = site // L
    col = site % L
    up = ((row - 1) % L) * L + col
    down = ((row + 1) % L) * L + col
    left = row * L + ((col - 1) % L)
    right = row * L + ((col + 1) % L)
    return [up, down, left, right]

def find_empty_and_pairs(lattice, L):
    """
    Finds all empty sites and empty-empty neighbor pairs.
    Returns:
        empty_sites (list): list of empty site indices.
        empty_pairs (list): list of tuples (site1, site2).
    """
    M = L * L
    empty_sites = []
    empty_pairs = []
    
    for i in range(M):
        if lattice[i] == 0:
            empty_sites.append(i)
            # Check right and down neighbors to avoid double counting pairs
            row = i // L
            col = i % L
            right = row * L + ((col + 1) % L)
            down = ((row + 1) % L) * L + col
            
            if lattice[right] == 0:
                empty_pairs.append((i, right))
            if lattice[down] == 0:
                empty_pairs.append((i, down))
                
    return empty_sites, empty_pairs

def run_zgb_bkl(y_CO, L=10, n_steps=5000, seed=None):
    """
    Runs the BKL simulation of the ZGB catalysis model.
    Lattice states: 0 = Empty, 1 = Adsorbed O, 2 = Adsorbed CO
    
    Returns:
        tuple: (time_history, CO_cov, O_cov, rxn_count)
    """
    rng = np.random.default_rng(seed)  # CORREGIDO (v6): explicit seed
    M = L * L
    lattice = np.zeros(M, dtype=int)
    
    # Pre-build neighbor lists
    neighbors = [get_neighbors(i, L) for i in range(M)]
    
    time_hist = []
    CO_cov_hist = []
    O_cov_hist = []
    
    t = 0.0
    rxn_total = 0
    
    # Rates
    k_CO = y_CO
    k_O2 = (1.0 - y_CO) / 2.0  # Normalized O2 adsorption rate per pair
    
    for step in range(n_steps):
        empty_sites, empty_pairs = find_empty_and_pairs(lattice, L)
        
        N_E = len(empty_sites)
        N_EE = len(empty_pairs)
        
        R_CO = N_E * k_CO
        R_O2 = N_EE * k_O2
        R_tot = R_CO + R_O2
        
        if R_tot == 0.0:
            # Poisoned state: no moves possible
            break
            
        # 1. Time step: dt = -ln(u) / R_tot
        dt = -np.log(1.0 - rng.random()) / R_tot   # CORREGIDO: 1 - u lies in (0, 1]; log(0) was possible
        t += dt
        
        # 2. Select event type
        u = rng.random() * R_tot
        if u < R_CO:
            # CO Adsorption
            site = empty_sites[rng.integers(0, N_E)]
            # Check O neighbors for reaction
            O_nbrs = [nbr for nbr in neighbors[site] if lattice[nbr] == 1]
            
            if O_nbrs:
                # Reaction: desorb both
                nbr_select = O_nbrs[rng.integers(0, len(O_nbrs))]
                lattice[nbr_select] = 0
                lattice[site] = 0
                rxn_total += 1
            else:
                # Adsorb CO
                lattice[site] = 2
        else:
            # O2 Adsorption
            pair = empty_pairs[rng.integers(0, N_EE)]
            s1, s2 = pair
            
            # Adsorb O on both
            lattice[s1] = 1
            lattice[s2] = 1
            
            # Resolve reaction for s1
            CO_nbrs1 = [nbr for nbr in neighbors[s1] if lattice[nbr] == 2]
            if CO_nbrs1:
                nbr_select = CO_nbrs1[rng.integers(0, len(CO_nbrs1))]
                lattice[nbr_select] = 0
                lattice[s1] = 0
                rxn_total += 1
                
            # Resolve reaction for s2 (only if s2 is still occupied by O)
            if lattice[s2] == 1:
                CO_nbrs2 = [nbr for nbr in neighbors[s2] if lattice[nbr] == 2]
                if CO_nbrs2:
                    nbr_select = CO_nbrs2[rng.integers(0, len(CO_nbrs2))]
                    lattice[nbr_select] = 0
                    lattice[s2] = 0
                    rxn_total += 1
                    
        if step % 20 == 0:
            time_hist.append(t)
            CO_cov_hist.append(np.sum(lattice == 2) / M)
            O_cov_hist.append(np.sum(lattice == 1) / M)
            
    # Always append the final state if not already recorded
    final_CO = np.sum(lattice == 2) / M
    final_O = np.sum(lattice == 1) / M
    if len(time_hist) == 0 or time_hist[-1] != t:
        time_hist.append(t)
        CO_cov_hist.append(final_CO)
        O_cov_hist.append(final_O)
            
    return np.array(time_hist), np.array(CO_cov_hist), np.array(O_cov_hist), rxn_total


def main():
    print("=== BKL ZGB Catalysis Model Simulation ===")
    L = 10
    n_steps = 10000
    
    # 1. Active reactive window point (y_CO = 0.45)
    print("Running active reactive window (y_CO = 0.45)...")
    t1, co1, o1, rxn1 = run_zgb_bkl(y_CO=0.45, L=L, n_steps=n_steps, seed=1)
    
    # 2. Poisoned state point (y_CO = 0.65)
    print("Running poisoned state (y_CO = 0.65)...")
    t2, co2, o2, rxn2 = run_zgb_bkl(y_CO=0.65, L=L, n_steps=n_steps, seed=2)
    
    # Plot results
    plt.figure(figsize=(10, 4))
    
    # Active state
    plt.subplot(1, 2, 1)
    plt.plot(t1, co1, 'b-', label='CO Coverage')
    plt.plot(t1, o1, 'g-', label='O Coverage')
    plt.plot(t1, 1.0 - co1 - o1, 'k--', label='Empty sites')
    plt.xlabel('Physical Time $t$')
    plt.ylabel('Surface Fraction')
    plt.title(f'Active Catalysis ($y_{{CO}} = 0.45$)')
    plt.grid(True)
    plt.legend()
    
    # Poisoned state
    plt.subplot(1, 2, 2)
    plt.plot(t2, co2, 'b-', label='CO Coverage')
    plt.plot(t2, o2, 'g-', label='O Coverage')
    plt.plot(t2, 1.0 - co2 - o2, 'k--', label='Empty sites')
    plt.xlabel('Physical Time $t$')
    plt.ylabel('Surface Fraction')
    plt.title(f'CO Poisoning ($y_{{CO}} = 0.65$)')
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    
    import os
    fig_dir = "../figuras"
    os.makedirs(fig_dir, exist_ok=True)
    fig_path = os.path.join(fig_dir, "fig_10_5_zgb_catalysis.png")
    plt.savefig(fig_path, dpi=300)
    print(f"Figure saved to: {fig_path}")
    
    # Sanity checks
    print(f"Reactions at y_CO=0.45: {rxn1}")
    print(f"Reactions at y_CO=0.65: {rxn2}")
    
    assert rxn1 > 50, "Catayltic reaction rate at y_CO = 0.45 is too low."
    assert co2[-1] > 0.9, "CO poisoning state was not reached at y_CO = 0.65."
    print("Verification successfully completed!")

if __name__ == "__main__":
    main()
