#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Monte Carlo simulation of a 3D hard-sphere gas in the grand canonical
ensemble (muVT), with the activity estimated from Carnahan-Starling and an
NpT-style initialization.

The script simulates hard spheres (diameter sigma) in a cubic box of volume V
at temperature T. The chemical potential mu is fixed implicitly through an
activity parameter Z, estimated from the Carnahan-Starling equation of state
so that the target packing fraction <eta> is reached. The number of particles
N fluctuates through insertion/deletion attempts.
"""

import numpy as np
import matplotlib.pyplot as plt
import random
import math
import time
from tqdm import tqdm # Progress bar
from scipy.spatial.distance import pdist, squareform # For g(r)
from mpl_toolkits.mplot3d import Axes3D # For the 3D plot
import seaborn as sns # For plot style

# --- Physical and simulation parameters ---
# System
N_TARGET = 64              # TARGET number of particles (desired <N>)
DIAMETRO_ESFERA = 1.0      # Diameter sigma (length unit)
RADIO_ESFERA = DIAMETRO_ESFERA / 2.0
VOL_ESFERA = (4./3.) * np.pi * RADIO_ESFERA**3
DIM = 3                    # Dimensions

# Target packing fraction
FRACCION_EMPAQ_TARGET = 0.40 # Adjust this value
if FRACCION_EMPAQ_TARGET <= 0 or FRACCION_EMPAQ_TARGET >= (np.pi / (3*np.sqrt(2))):
    raise ValueError(f"Target packing fraction ({FRACCION_EMPAQ_TARGET:.3f}) outside the physical range (0, ~0.74)")

# Compute V and L from N_TARGET and eta_target
rho_target = FRACCION_EMPAQ_TARGET / VOL_ESFERA if VOL_ESFERA > 0 else 0
if rho_target <= 0: raise ValueError("Target density must be positive")
V = N_TARGET / rho_target
L = V**(1.0/DIM)

# Thermodynamic conditions
T = 1.0                    # Temperature (units with kb=1)
kb = 1.0                   # Boltzmann constant
beta = 1.0 / (kb * T)      # beta = 1/T

# --- Activity Z estimated from Carnahan-Starling ---
def calcular_actividad_cs(n_target, eta_target):
    """Estimate the activity parameter Z = N_target * exp(beta*mu_ex) from CS (3D)."""
    if DIM != 3:
         print("Warning: the CS estimate of Z is only implemented in 3D. Using Z=N_target.")
         return float(n_target)
    if eta_target <= 0 or eta_target >= 1.0:
        print(f"Warning: eta_target ({eta_target:.3f}) is invalid for CS. Using Z=N_target.")
        return float(n_target)

    numerator = eta_target * (8.0 - 9.0 * eta_target + 3.0 * eta_target**2)
    denominator = (1.0 - eta_target)**3
    if abs(denominator) < 1e-12: # Avoid division by zero
        beta_mu_ex = np.inf
    else:
        beta_mu_ex = numerator / denominator

    try:
        # np.exp handles a possibly infinite exponent
        activity = n_target * np.exp(beta_mu_ex)
        # Cap the activity if it is too large (a sign of instability near eta=1)
        activity = min(activity, n_target * 1e9)
    except OverflowError:
        activity = n_target * 1e9

    # Make sure the activity is not zero or negative
    activity = max(activity, 1e-9)

    return activity

activity_param = calcular_actividad_cs(N_TARGET, FRACCION_EMPAQ_TARGET)

# --- Simulation parameters ---
n_steps = 500000   # More steps for GCMC
eq_fraction = 0.4  # Longer equilibration for GCMC
move_probability = 0.8 # Probability of attempting a move
delta_max_move = 0.05 * DIAMETRO_ESFERA # Tune for ~50% acceptance

# g(r) parameters
calc_g_r = True
dr_g_r = 0.02 * DIAMETRO_ESFERA
r_max_g_r = L / 2.0 # Based on the computed L
n_bins_g_r = int(r_max_g_r / dr_g_r) if L > 0 and dr_g_r > 0 else 0
if n_bins_g_r <= 0: calc_g_r = False

# Random seed
SEMILLA_ALEATORIA = 42
random.seed(SEMILLA_ALEATORIA)
np.random.seed(SEMILLA_ALEATORIA)

# --- System data structure ---
# List of numpy arrays [x, y, z]. Global variable.
positions = []

# --- Helper and PBC functions ---
def distancia_min_imagen_pbc(dr, box_L):
    """Apply the minimum-image convention to a difference vector dr."""
    return dr - box_L * np.rint(dr / box_L)

def verificar_solapamiento_unica(pos_nueva, indice_ignorar, current_positions_list, box_L, diametro_sq):
    """Check whether 'pos_nueva' overlaps any other existing particle (list version)."""
    N_current = len(current_positions_list)
    if N_current == 0: return False
    # If we are moving the only particle, there is nothing to check against
    if N_current == 1 and indice_ignorar == 0: return False

    for j, pos_j in enumerate(current_positions_list):
        if indice_ignorar is not None and indice_ignorar == j:
            continue
        dr = distancia_min_imagen_pbc(pos_nueva - pos_j, box_L)
        distancia_sq = np.sum(dr**2)
        if distancia_sq < diametro_sq:
            return True # Overlap found
    return False # No overlap

def verificar_solapamiento_total(current_positions_array, box_L, diametro_sq):
    """Check whether there is ANY overlap in the given configuration (numpy array version)."""
    N_current = current_positions_array.shape[0]
    if N_current <= 1: return False
    try:
        dist_sq_vector = pdist(current_positions_array,
                               lambda u, v: np.sum(distancia_min_imagen_pbc(u-v, box_L)**2))
        return np.any(dist_sq_vector < diametro_sq)
    except ValueError: # Can happen if only 1 particle is left after filtering
        return False
    except Exception as e:
        print(f"Error in pdist (verificar_solapamiento_total): {e}")
        return True # Assume overlap on error


# --- Initialization (adapted from the NpT script) ---
def inicializar_configuracion_hs(N_init, L_init, diametro):
    """Initialize non-overlapping positions. Returns a list of positions."""
    print(f"Initializing {N_init} spheres in an initial box L={L_init:.3e}...")
    diametro_sq = diametro**2
    initial_positions = [] # Local list

    vol_esfera_init = (4./3.) * np.pi * (diametro/2.0)**3 if DIM == 3 else np.pi * (diametro/2.0)**2
    eta_init_calc = N_init * vol_esfera_init / L_init**DIM if L_init > 0 else 0

    if DIM == 3 and N_init >= 4 and eta_init_calc > 0.01:
        print(f"Initializing on an FCC lattice (eta_init={eta_init_calc:.3f})...")
        ucell = 0.5 * np.array([[0,1,1],[1,0,1],[1,1,0],[0,0,0]])
        n_ucell_req = math.ceil(N_init / 4.0)
        nx = math.ceil(n_ucell_req**(1.0/3.0))
        if nx <= 0: nx = 1
        a_ucell = L_init / nx
        count = 0
        pos_temp_list = []
        for ix in range(nx):
            for iy in range(nx):
                for iz in range(nx):
                    for iatom in range(4):
                         if count < N_init:
                             pos = (np.array([ix,iy,iz]) + ucell[iatom]) * a_ucell
                             pos += np.random.uniform(-0.01*a_ucell, 0.01*a_ucell, size=DIM)
                             pos_temp_list.append(pos % L_init)
                             count += 1
                         else: break
                    if count >= N_init: break
                if count >= N_init: break
            if count >= N_init: break
        initial_positions = pos_temp_list
    else:
         print("Initializing at random...")
         pos_temp_list = []
         n_colocadas = 0
         intentos_max_total = N_init * 1000
         intentos_total = 0
         while n_colocadas < N_init and intentos_total < intentos_max_total:
             pos_intento = np.random.uniform(0.0, L_init, size=DIM)
             if not verificar_solapamiento_unica(pos_intento, None, pos_temp_list, L_init, diametro_sq):
                 pos_temp_list.append(pos_intento)
                 n_colocadas += 1
             intentos_total += 1
         if n_colocadas < N_init:
              raise RuntimeError(f"Could not place the particles at random without overlap after {intentos_total} attempts. Eta={eta_init_calc:.3f}.")
         initial_positions = pos_temp_list

    # Check the final configuration for overlaps
    if verificar_solapamiento_total(np.array(initial_positions), L_init, diametro_sq):
         print(f"WARNING: the initial configuration L={L_init:.3e} has overlaps after initialization!")
    else:
         print(f"Initial configuration generated with N={len(initial_positions)}.")

    return initial_positions


# --- GCMC functions (read/modify the global list 'positions') ---
def add_particle_gcmc(box_L):
    """Draw ONE random position and add a particle there if it does not overlap.

    CORREGIDO: the earlier version retried up to 100 random positions until it found a
    non-overlapping one. That inflates the insertion probability and breaks detailed
    balance (the run ends at eta = 0.486 instead of 0.40). A single trial position,
    rejected if it overlaps, is the correct move (the same correction that
    rl_3_1_hard_spheres_gcmc_book.py applies).
    """
    global positions
    diametro_sq = DIAMETRO_ESFERA**2
    pos_intento = np.random.uniform(0.0, box_L, size=DIM)
    if not verificar_solapamiento_unica(pos_intento, None, positions, box_L, diametro_sq):
        positions.append(pos_intento)
        return True
    return False

def remove_particle_gcmc(index):
    """Remove the particle at the given index."""
    global positions
    N_current = len(positions)
    if N_current == 0 or index < 0 or index >= N_current: return
    last_idx = N_current - 1
    if index != last_idx:
        positions[index] = positions[last_idx]
    positions.pop()

def mover_particula_gcmc(delta_max):
    """Attempt to move a random particle."""
    global positions, L
    N = len(positions)
    if N == 0: return False
    idx = np.random.randint(0, N)
    pos_actual = positions[idx]
    desplazamiento = np.random.uniform(-delta_max, delta_max, size=DIM)
    pos_nueva_temp = pos_actual + desplazamiento
    pos_nueva = pos_nueva_temp % L
    if not verificar_solapamiento_unica(pos_nueva, idx, positions, L, DIAMETRO_ESFERA**2):
        positions[idx] = pos_nueva
        return True
    else:
        return False

def trial_create_hs(N, box_L, activity_param):
    """Attempt to create a hard-sphere particle."""
    prob_acc_thermo = activity_param / (N + 1.0) if N >= 0 else 0
    acceptance_ratio_thermo = min(1.0, prob_acc_thermo)
    if random.random() < acceptance_ratio_thermo:
        if add_particle_gcmc(box_L): return True
        else: return False
    else: return False

def trial_destroy_hs(N, activity_param):
    """Attempt to destroy a random particle."""
    if N <= 0: return False
    # Guard against division by zero when activity_param is tiny or zero
    if activity_param < 1e-20: return True # If Z is almost 0, always destroy

    prob_acc_thermo = N / activity_param
    acceptance_ratio_thermo = min(1.0, prob_acc_thermo)
    if random.random() < acceptance_ratio_thermo:
        idx_to_remove = random.randint(0, N - 1)
        remove_particle_gcmc(idx_to_remove)
        return True
    else: return False

# --- g(r) ---
def calcular_g_r_hs(posiciones_list, L_actual, N_actual, diametro, r_max, n_bins_param):
    """Compute g(r) for the current configuration (list version)."""
    if N_actual < 2 or n_bins_param <= 0 or L_actual <= 0:
        radii = np.linspace(0, r_max, n_bins_param + 1)[:-1] + (r_max/n_bins_param)/2.0 if n_bins_param > 0 else np.array([])
        return radii, np.zeros(n_bins_param)
    rho_global = N_actual / (L_actual**DIM)
    dr = r_max / n_bins_param
    radii = np.linspace(dr/2.0, r_max - dr/2.0, n_bins_param)
    g_r_hist = np.zeros(n_bins_param)
    posiciones_array = np.array(posiciones_list)
    if posiciones_array.ndim != 2 or posiciones_array.shape[0] < 2 or posiciones_array.shape[1] != DIM:
        return radii, g_r_hist
    try:
        dist_sq_matrix = squareform(pdist(posiciones_array, metric=lambda u, v: np.sum(distancia_min_imagen_pbc(u-v, L_actual)**2)))
        np.fill_diagonal(dist_sq_matrix, np.inf)
        dist_matrix = np.sqrt(dist_sq_matrix)
        valid_distances = dist_matrix[dist_matrix < r_max]
        if valid_distances.size > 0:
            hist, bin_edges = np.histogram(valid_distances, bins=n_bins_param, range=(0, r_max))
            for i in range(n_bins_param):
                r_lower = bin_edges[i]; r_upper = bin_edges[i+1]
                if DIM == 3: vol_capa = (4./3.) * np.pi * (r_upper**3 - r_lower**3)
                elif DIM == 2: vol_capa = np.pi * (r_upper**2 - r_lower**2)
                else: vol_capa = 2.0 * dr
                norm_factor = N_actual * rho_global * vol_capa
                if norm_factor > 1e-12: g_r_hist[i] = hist[i] / norm_factor
    except Exception as e:
        print(f"Error computing g(r): {e}")
        return radii, np.zeros(n_bins_param)
    return radii, g_r_hist

# --- Main GCMC simulation ---
def run_simulation_gcmc_hs(box_L, activity_param_in, diametro,
                           n_steps, eq_fraction, move_prob, delta_move):
    """Run the full GCMC simulation of hard spheres."""
    global positions # Reads and modifies the global list

    print("Generating the initial configuration...")
    # Initialize and assign to the global variable 'positions'
    positions = inicializar_configuracion_hs(N_TARGET, box_L, diametro)
    print(f"Initial configuration with {len(positions)} particles.")

    print("\nStarting the muVT hard-sphere simulation...")
    print(f"Volume V = {box_L**3:.3e}, L = {box_L:.3e}")
    print(f"Temperature T = {T:.1f}")
    print(f"Activity Z (CS estimate for eta={FRACCION_EMPAQ_TARGET:.3f}) = {activity_param_in:.3f}")
    print(f"Sphere diameter sigma = {diametro:.3e}")
    print(f"MC steps = {n_steps}")

    n_eq_steps = int(n_steps * eq_fraction)

    N_history = []
    n_create_attempts, n_create_accepted = 0, 0
    n_destroy_attempts, n_destroy_accepted = 0, 0
    n_move_attempts, n_move_accepted = 0, 0

    g_r_sum = np.zeros(n_bins_g_r) if calc_g_r and n_bins_g_r > 0 else None
    n_g_r_samples = 0
    r_max_gr_fixed = box_L / 2.0
    radii_g_r_fixed = None
    if calc_g_r and n_bins_g_r > 0:
        radii_g_r_fixed = np.linspace(dr_g_r/2.0, r_max_gr_fixed - dr_g_r/2.0, n_bins_g_r)


    start_time = time.time()

    for step in tqdm(range(n_steps), desc="GCMC HS steps"):
        current_N = len(positions)
        rand_choice = random.random()

        if rand_choice < move_prob:
            n_move_attempts += 1
            if mover_particula_gcmc(delta_move): n_move_accepted += 1
        elif rand_choice < move_prob + (1.0 - move_prob) / 2.0:
             n_create_attempts += 1
             if trial_create_hs(current_N, box_L, activity_param_in): n_create_accepted += 1
        else:
             n_destroy_attempts += 1
             if trial_destroy_hs(current_N, activity_param_in): n_destroy_accepted += 1

        current_N_after = len(positions)
        if step >= n_eq_steps:
            N_history.append(current_N_after)
            if calc_g_r and g_r_sum is not None and step % (max(1, n_steps // 1000)) == 0:
                 if current_N_after >= 2:
                    _, g_r_current = calcular_g_r_hs(positions, box_L, current_N_after, diametro, r_max_gr_fixed, n_bins_g_r)
                    if np.all(np.isfinite(g_r_current)):
                         g_r_sum += g_r_current
                         n_g_r_samples += 1

    end_time = time.time()
    tiempo_total = end_time - start_time
    print(f"Simulation finished in {tiempo_total:.2f} seconds.")

    N_history_np = np.array(N_history)
    N_avg = np.mean(N_history_np) if N_history else 0
    N_std = np.std(N_history_np) if N_history else 0
    eta_avg = N_avg * VOL_ESFERA / V if V > 0 else 0
    rho_avg = N_avg / V if V > 0 else 0

    acc_rate_create = (n_create_accepted / n_create_attempts * 100) if n_create_attempts > 0 else 0
    acc_rate_destroy = (n_destroy_accepted / n_destroy_attempts * 100) if n_destroy_attempts > 0 else 0
    acc_rate_move = (n_move_accepted / n_move_attempts * 100) if n_move_attempts > 0 else 0

    g_r_avg = g_r_sum / n_g_r_samples if calc_g_r and g_r_sum is not None and n_g_r_samples > 0 else np.zeros(n_bins_g_r if n_bins_g_r>0 else 1)


    print("\n--- GCMC simulation results (hard spheres) ---")
    print(f"Target N = {N_TARGET}")
    print(f"Target packing fraction eta_target = {FRACCION_EMPAQ_TARGET:.4f}")
    print(f"Activity Z used (CS estimate) = {activity_param_in:.3f}")
    print("------------------------------------------------------")
    print(f"Mean number <N>_sim = {N_avg:.3f}")
    print(f"Mean density rho_sim = {rho_avg:.3e}")
    print(f"Mean packing fraction eta_sim = {eta_avg:.4f}")
    print(f"Standard deviation of N, sigma_N = {N_std:.3f}")
    print(f"Creation acceptance: {acc_rate_create:.2f}%")
    print(f"Destruction acceptance: {acc_rate_destroy:.2f}%")
    print(f"Move acceptance: {acc_rate_move:.2f}%")

    final_positions = np.array(positions)
    return N_history_np, N_avg, N_std, final_positions, radii_g_r_fixed, g_r_avg


# --- Plotting ---
def plot_results_gcmc_hs(N_history, N_avg, N_std, activity_param_plot,
                         positions_plot, box_L, radii, g_r, diametro_plot):
    """Plot the GCMC results."""
    print("Generating plots...")
    sns.set_theme(style="darkgrid")

    # Figure 1: N versus MC step
    fig1, ax1 = plt.subplots(figsize=(10, 5))
    if N_history.size > 0:
        steps_prod = np.arange(len(N_history))
        ax1.plot(steps_prod, N_history, '-', lw=0.5, alpha=0.7, label='N(step)')
    ax1.axhline(N_avg, color='r', linestyle='-', lw=2, label=f'<N>_sim = {N_avg:.2f}')
    ax1.axhline(activity_param_plot, color='purple', linestyle=':', lw=2, label=f'Activity Z = {activity_param_plot:.2f}')
    ax1.axhline(N_TARGET, color='orange', linestyle='--', lw=2, label=f'N Target = {N_TARGET}')
    ax1.set_xlabel('Monte Carlo step (production)')
    ax1.set_ylabel('Number of particles (N)')
    ax1.set_title('Number of particles versus step (GCMC hard spheres)')
    ax1.legend()
    ax1.grid(True)
    plt.tight_layout()
    plt.savefig('gcmc_hs_N_vs_step_CS.png', dpi=300)

    # Figure 2: histogram of N
    fig2, ax2 = plt.subplots(figsize=(8, 6))
    if N_history.size > 0:
        min_N, max_N = int(np.min(N_history)), int(np.max(N_history))
        bins = np.arange(min_N, max_N + 2) - 0.5
        sns.histplot(N_history, bins=bins, stat='probability', kde=False, ax=ax2,
                     alpha=0.7, label='N distribution (sim.)')
    ax2.axvline(N_avg, color='r', linestyle='-', lw=2, label=f'<N>_sim = {N_avg:.2f}')
    ax2.set_xlabel('Number of particles (N)')
    ax2.set_ylabel('Probability P(N)')
    ax2.set_title('Histogram of the number of particles')
    ax2.legend()
    ax2.grid(True)
    plt.tight_layout()
    plt.savefig('gcmc_hs_N_histogram_CS.png', dpi=300)

    # Figure 3: g(r) (if computed)
    if calc_g_r and radii is not None and g_r is not None and radii.size > 0 and np.any(g_r>0):
         fig3, ax3 = plt.subplots(figsize=(8, 6))
         rho_avg_plot = N_avg / (box_L**DIM) if box_L > 0 else 0
         vol_esfera_plot = (4./3.)*np.pi*(diametro_plot/2.0)**3 if DIM==3 else np.pi*(diametro_plot/2.0)**2
         eta_avg_plot = rho_avg_plot * vol_esfera_plot
         ax3.plot(radii / diametro_plot, g_r, '.-', markersize=6, linewidth=1.5, label='g(r) GCMC simulation')
         ax3.axhline(1.0, color='grey', linestyle='--', label='Ideal gas (g(r)=1)')
         ax3.axvline(1.0, color='black', linestyle=':', label=r'Contact (r=$\sigma$)')
         ax3.set_xlabel(r'Reduced distance ($r / \sigma$)')
         ax3.set_ylabel('Radial distribution function $g(r)$')
         ax3.set_title(f'g(r) GCMC hard spheres (<N>={N_avg:.1f}, <$\\eta$>={eta_avg_plot:.3f})')
         ax3.set_xlim(0, r_max_g_r / diametro_plot if diametro_plot > 0 else r_max_g_r)
         ax3.set_ylim(bottom=-0.1)
         ax3.legend()
         ax3.grid(True)
         plt.tight_layout()
         plt.savefig('gcmc_hs_g_r_CS.png', dpi=300)
    elif calc_g_r:
         print("Warning: no valid g(r) data to plot.")

    # Figure 4: final 3D configuration (optional)
    if positions_plot.shape[0] > 0 and DIM == 3:
        fig4 = plt.figure(figsize=(8, 8))
        ax4 = fig4.add_subplot(111, projection='3d')
        pos_array_final = np.array(positions_plot) # Make sure it is a numpy array
        ax4.scatter(pos_array_final[:, 0], pos_array_final[:, 1], pos_array_final[:, 2], s=20, alpha=0.7)
        ax4.set_xlim(0, box_L); ax4.set_ylim(0, box_L); ax4.set_zlim(0, box_L)
        ax4.set_xlabel('X'); ax4.set_ylabel('Y'); ax4.set_zlabel('Z')
        ax4.set_title(f'Final GCMC HS configuration (N={positions_plot.shape[0]})')
        plt.tight_layout()
        plt.savefig('gcmc_hs_final_config_CS.png', dpi=300)

    print("Plots generated and saved as .png")
    plt.show()

# --- Main ---
if __name__ == "__main__":
    # Run the simulation with the CS activity
    N_hist, N_prom, N_stdev, pos_fin, radii_fin, g_r_fin = run_simulation_gcmc_hs(
        L, activity_param, DIAMETRO_ESFERA, n_steps, eq_fraction,
        move_probability, delta_max_move
    )

    # Plot the results if there are production data
    if N_hist.size > 0:
        plot_results_gcmc_hs(N_hist, N_prom, N_stdev, activity_param,
                           pos_fin, L, radii_fin, g_r_fin, DIAMETRO_ESFERA)
    else:
        print("No production data to plot.")