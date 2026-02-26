#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
gcmc_ideal_gas_pbc_dashboard_en.py:
Live dashboard for GCMC (μVT) simulation of an Ideal Gas.
Validates the convergence of the N distribution to a Poisson.
"""

import numpy as np
import random
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from scipy.stats import poisson # For the theoretical curve

# --- 1. Simulation Functions ---

def apply_pbc(positions, box_size):
    """Applies periodic boundary conditions (PBC) in a box [0, L)."""
    return np.remainder(positions, box_size)

# --- 2. Simulation Parameters ---
BOX_SIZE = 10.0          # Side of the box
VOLUME = BOX_SIZE**2     # Volume (2D)
DIMENSIONS = 2           # 2D for visualization
TEMPERATURE = 1.0        # kT (T)

# --- GCMC Key Parameter ---
# This is the 'activity' parameter from your script.
# (the operational parameter z' = activity * V / lambda_T^3)
# For an ideal gas, this is equal to the target average N.
# We set it to 80 for a good visualization.
ACTIVITY = 80.0

# --- Algorithm Parameters ---
# Proportion of move attempts
N_GCMC_ATTEMPTS = int(ACTIVITY * 0.2) # e.g., 20% of N_target

# --- 3. Global Simulation Variables ---
# GCMC is easier with a list of positions, as N changes
positions = [] # Start empty
for _ in range(int(ACTIVITY)): # Start with N_target particles
    positions.append(np.random.rand(DIMENSIONS) * BOX_SIZE)

# --- 4. Statistics Variables ---
n_history = []              # History of N for the histogram
frame_count = 0             # Frame counter

# --- 5. Visualization Setup (Subplots) ---
fig, ax = plt.subplots(1, 2, figsize=(13, 6))

# --- Plot 1: Particles (ax[0]) ---
ax[0].set_aspect('equal')
ax[0].set_title(r"GCMC Simulation (Live, $\mu$VT)")
ax[0].set_xlabel("X Position")
ax[0].set_ylabel("Y Position")
# We start with the initial data, 'scat' will be updated
scat_data = np.array(positions)
scat = ax[0].scatter(scat_data[:,0], scat_data[:,1], c='green', s=15, alpha=0.7)
ax[0].set_xlim(0, BOX_SIZE)
ax[0].set_ylim(0, BOX_SIZE)
frame_text = ax[0].text(0.02, 1.01, '', transform=ax[0].transAxes)

# --- Plot 2: Histogram of N (ax[1]) ---
ax[1].set_title(r"Distribution of N vs. Poisson($\lambda = $ activity)")
ax[1].set_xlabel("Number of Particles (N)")
ax[1].set_ylabel("Probability P(N)")

# Set up the bins for the histogram
N_TARGET_AVG = ACTIVITY
N_MIN_PLOT = max(0, int(N_TARGET_AVG - 3 * np.sqrt(N_TARGET_AVG)))
N_MAX_PLOT = int(N_TARGET_AVG + 3 * np.sqrt(N_TARGET_AVG))
bins = np.arange(N_MIN_PLOT, N_MAX_PLOT + 1)
# Container for the histogram bars
bar_container = ax[1].bar(bins[:-1], np.zeros(len(bins)-1), 
                          align='center', width=0.9, alpha=0.7, label='P(N) Simulated')

# Plot the theoretical Poisson distribution
k = np.arange(N_MIN_PLOT, N_MAX_PLOT)
theoretical_pmf = poisson.pmf(k, N_TARGET_AVG)
ax[1].plot(k, theoretical_pmf, 'r-o', markersize=4, label=f'Poisson($\lambda$={ACTIVITY})')

ax[1].set_xlim(N_MIN_PLOT, N_MAX_PLOT)
ax[1].set_ylim(0, np.max(theoretical_pmf) * 1.2)
ax[1].legend()

plt.tight_layout()

# --- 6. GCMC Movement Functions (Based on your script) ---

def particle_move(pos_list, L, delta_m):
    """Moves a random particle (always accepted)."""
    if not pos_list: return # Nothing to move
    
    idx = random.randint(0, len(pos_list) - 1)
    old_pos = pos_list[idx]
    disp = (np.random.rand(DIMENSIONS) - 0.5) * 2 * delta_m
    new_pos = old_pos + disp
    pos_list[idx] = apply_pbc(new_pos, L)

def trial_create(pos_list, L, activity):
    """
    Attempts the creation of an atom (your 'trial_create').
    Simplified for ideal gas (Delta_U = 0).
    """
    N = len(pos_list)
    Ntrial = N + 1
    
    # This is the simplification of your logic:
    # DELTCB = - math.log(activity / float(Ntrial))
    # p_acc = math.exp(-DELTCB) -> activity / float(Ntrial)
    p_acc = min(1.0, activity / float(Ntrial))
    
    if random.random() < p_acc:
        # Generate random position (applying PBC immediately)
        new_pos = apply_pbc(np.random.rand(DIMENSIONS) * L, L)
        pos_list.append(new_pos)
        return True
    return False

def trial_destroy(pos_list, activity):
    """
    Attempts the destruction of an atom (your 'trial_destroy').
    Simplified for ideal gas (Delta_U = 0).
    """
    N = len(pos_list)
    if N == 0: return False # Nothing to delete
    
    # This is the simplification of your logic:
    # DELTDB = - math.log(float(N) / activity)
    # p_acc = math.exp(-DELTDB) -> float(N) / activity
    p_acc = min(1.0, float(N) / activity)
    
    if random.random() < p_acc:
        idx_del = random.randint(0, N - 1)
        pos_list.pop(idx_del) # Removes from list
        return True
    return False

# --- 7. Animation / Simulation Loop ---

def update(frame):
    """Function called by FuncAnimation every frame."""
    global positions, n_history, frame_count
    
    frame_count += 1
    
    # --- One "Sweep" MC ---
    # 1. Particle Moves (N attempts) - ADDED
    N_current = len(positions)
    for _ in range(N_current):
        particle_move(positions, BOX_SIZE, 0.5) # delta_move = 0.5
    
    # 2. GCMC Moves (Insert/Delete) - From your script
    for _ in range(N_GCMC_ATTEMPTS):
        if random.random() < 0.5:
            trial_create(positions, BOX_SIZE, ACTIVITY)
        else:
            trial_destroy(positions, ACTIVITY)

    # --- Update Statistics ---
    n_history.append(len(positions))

    # --- Update Plots ---
    
    # Plot 1: Particles
    if positions: # If the list is not empty
        np_pos = np.array(positions)
        scat.set_offsets(np_pos)
    else:
        scat.set_offsets(np.empty((0, 2))) # Plot empty
        
    frame_text.set_text(f'Frame: {frame} | N_current: {len(positions)}')

    # Plot 2: Histogram (Update only every 10 frames for efficiency)
    if frame % 10 == 0 and n_history:
        # Calculate P(N) histogram
        hist, _ = np.histogram(n_history, bins=np.arange(N_MIN_PLOT, N_MAX_PLOT + 2))
        
        # Normalize to get Probability
        hist_norm = hist / len(n_history)
        
        # Update the bar heights
        for i, (count, rect) in enumerate(zip(hist_norm, bar_container.patches)):
            rect.set_height(count)

    return scat, frame_text, *bar_container.patches,

# --- 8. Run the Animation ---
ani = animation.FuncAnimation(fig, update, frames=None,
                            interval=1,
                            blit=False, # blit=False is more robust for GCMC
                            cache_frame_data=False)

plt.show()

print("\nSimulation (GCMC dashboard) complete.")
