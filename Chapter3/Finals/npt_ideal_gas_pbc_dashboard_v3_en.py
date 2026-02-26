#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
npt_ideal_gas_pbc_dashboard_v3_en.py:
Live dashboard for NpT simulation using Real Physical Constants
and Periodic Boundary Conditions (PBC).
"""

import numpy as np
import random
import matplotlib.pyplot as plt
import matplotlib.animation as animation

# --- 1. Simulation Functions ---

def apply_pbc(positions, box_size):
    """Applies periodic boundary conditions (PBC) in a box [0, L)."""
    return np.remainder(positions, box_size)

# --- 2. Simulation Parameters (from original script) ---
N = 100                  # Reduced from 400 for visualization
T = 273                  # Temperature (K)
P = 1e5                  # Constant Pressure (Pa)
k_B = 1.38e-23           # Boltzmann Constant (J/K)
DIMENSIONS = 2           # Simplified to 2D for the dashboard

# --- Theoretical Value (Our "Red Line") ---
V_IDEAL = (N * k_B * T) / P
L_IDEAL = (V_IDEAL)**(1/DIMENSIONS)
print(f"Theoretical Volume Value (V_ideal): {V_IDEAL:.2e} m²")
print(f"Theoretical Side Value (L_ideal): {L_IDEAL:.2e} m")

# --- Algorithm Parameters ---
current_volume = V_IDEAL
current_box_size = L_IDEAL
positions = np.random.uniform(0, current_box_size, (N, DIMENSIONS))

delta_move = 0.05 * current_box_size  # 5% of side length
delta_vol = 0.05 * current_volume     # 5% of volume
beta = 1 / (k_B * T)
MOVE_RATIO = 0.5 # 50% particle moves, 50% volume moves

# --- 4. Statistics Variables ---
volume_history = []
cumulative_volume_sum = 0.0
frame_count = 0
accepted_moves = 0
accepted_volume_moves = 0
total_moves_attempted = 0
total_vol_moves_attempted = 0

# --- 5. Visualization Setup (Subplots) ---
fig, ax = plt.subplots(1, 2, figsize=(13, 6))

# --- Plot 1: Particles (ax[0]) ---
ax[0].set_aspect('equal')
ax[0].set_title("NpT Simulation (with PBC)") # <-- Updated title
ax[0].set_xlabel("X Position (m)")
ax[0].set_ylabel("Y Position (m)")
scat = ax[0].scatter(positions[:, 0], positions[:, 1], c='blue', s=20)
frame_text = ax[0].text(0.02, 1.01, '', transform=ax[0].transAxes)

# --- Plot 2: Volume (ax[1]) ---
ax[1].set_title("Volume (V) vs. Time")
ax[1].set_xlabel("MC Step (Sweep)")
ax[1].set_ylabel(f"Volume (m^{DIMENSIONS})")
ax[1].axhline(V_IDEAL, color='r', linestyle='--', label=f'V_ideal = {V_IDEAL:.2e}')
vol_line, = ax[1].plot([], [], 'o-', markersize=2, label='V(t)')
avg_line, = ax[1].plot([], [], color='g', lw=2, label='<V>(t) (Average)')
ax[1].set_ylim(V_IDEAL * 0.7, V_IDEAL * 1.3)
ax[1].set_xlim(0, 500)
ax[1].legend()

plt.tight_layout()

# --- 6. Movement Functions (Adapted for PBC) ---

def particle_move_pbc(N, pos, L, delta_m):
    """
    Attempts to move a particle.
    ADAPTATION: Uses PBC. For an ideal gas, this is always accepted.
    """
    i = np.random.randint(N)
    old_pos = pos[i]
    new_pos = old_pos + np.random.uniform(-delta_m, delta_m, size=DIMENSIONS)

    # ADAPTATION: Implementing PBC instead of hard walls
    pos[i] = apply_pbc(new_pos, L)
    
    return True # Accepted

def volume_move(N, T, P, beta, pos, V, L, delta_V_max):
    """
    Attempts to change the volume.
    (This function was already correct and is PBC compatible)
    """
    global positions # Need to modify the global array
    
    V_old = V
    L_old = L
    
    delta_V = np.random.uniform(-delta_V_max, delta_V_max)
    V_new = V_old + delta_V

    if V_new <= 0:
        return False, V_old, L_old
    
    L_new = V_new**(1/DIMENSIONS)
    
    p_accept = min(1, np.exp(-beta * (P * delta_V) + N * np.log(V_new / V_old)))

    if np.random.rand() < p_accept:
        scale_factor = L_new / L_old
        positions *= scale_factor
        # Important! Apply PBC after scaling to keep particles in [0, L_new)
        positions = apply_pbc(positions, L_new) 
        return True, V_new, L_new
    else:
        return False, V_old, L_old

# --- 7. Animation / Simulation Loop ---

def update(frame):
    """Function called by FuncAnimation every frame."""
    global current_volume, current_box_size, positions
    global cumulative_volume_sum, frame_count
    global accepted_moves, accepted_volume_moves
    global total_moves_attempted, total_vol_moves_attempted
    
    frame_count += 1
    
    for _ in range(N):
        if random.random() < MOVE_RATIO:
            # Particle Move
            total_moves_attempted += 1
            # Use the new function with PBC
            if particle_move_pbc(N, positions, current_box_size, delta_move):
                accepted_moves += 1
        else:
            # Volume Move
            total_vol_moves_attempted += 1
            accepted, V, L = volume_move(N, T, P, beta, 
                                        positions, current_volume, current_box_size, 
                                        delta_vol)
            if accepted:
                accepted_volume_moves += 1
            current_volume = V
            current_box_size = L

    # --- Update Statistics ---
    cumulative_volume_sum += current_volume
    volume_history.append(current_volume)
    if len(volume_history) > 500:
        volume_history.pop(0)
    
    # --- Update Plots ---
    scat.set_offsets(positions)
    ax[0].set_xlim(0, current_box_size)
    ax[0].set_ylim(0, current_box_size)
    
    acc_mov = (accepted_moves / total_moves_attempted * 100) if total_moves_attempted > 0 else 0
    acc_vol = (accepted_volume_moves / total_vol_moves_attempted * 100) if total_vol_moves_attempted > 0 else 0
    frame_text.set_text(f'Frame: {frame} | V_current: {current_volume:.2e}\n'
                        f'Acc. Part: {acc_mov:.1f}% | Acc. Vol: {acc_vol:.1f}%')

    # Plot 2: Volume
    x_history = np.arange(max(0, frame_count - len(volume_history)), frame_count)
    vol_line.set_data(x_history, volume_history)
    
    avg_vol = cumulative_volume_sum / frame_count
    avg_line.set_data([0, frame_count], [avg_vol, avg_vol])
    
    if frame_count > 500:
        ax[1].set_xlim(frame_count - 500, frame_count)
    if frame_count % 100 == 0 and frame_count > 0:
        avg_std = np.std(volume_history)
        if avg_std > 0: # Avoid errors if volume hasn't fluctuated
            ax[1].set_ylim(avg_vol - 4*avg_std, avg_vol + 4*avg_std)

    return scat, vol_line, avg_line, frame_text,

# --- 8. Run the Animation ---
ani = animation.FuncAnimation(fig, update, frames=None,
                            interval=1, # Max speed
                            blit=False, # blit=False is REQUIRED for changing axes
                            cache_frame_data=False)

plt.show()

print("\nSimulation (NpT dashboard with PBC) complete.")
