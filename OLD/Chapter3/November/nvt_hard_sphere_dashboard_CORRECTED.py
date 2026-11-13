# -*- coding: utf-8 -*-
"""
Created on Thu Nov 13 17:04:16 2025

@author: Adm
"""

#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
nvt_hard_sphere_dashboard_CORRECTED.py:
Live dashboard for MC-NVT simulation of Hard Spheres.
Shows the fluid and the convergence of the Radial Distribution Function, g(r).
Version with visualization and normalization bugs CORRECTED!
"""

import numpy as np
import random
import matplotlib.pyplot as plt
import matplotlib.animation as animation

# --- 1. Simulation Parameters ---
# Use a perfect square for 2D NVT (e.g., 7x7=49)
N = 49                   # Number of particles (perfect square 7x7)
DIMENSIONS = 2           # Dimensionality (2D for the dashboard)
SIGMA = 1.0              # Diameter of the hard sphere (arbitrary units)

# Set your density here.
PHI = 0.01 # Packing fraction

# Calculate the box side length L from N, SIGMA, and PHI
L = np.sqrt(N * np.pi * (SIGMA/2)**2 / PHI)
DELTA_MAX = 0.1 * L      # Maximum move size

print(f"--- Simulation Parameters ---")
print(f"Target N Particles: {N}")
print(f"Target Density PHI: {PHI:.2f}")
print(f"Box Side (calculated): {L:.4f}")
print(f"---------------------------------")


# --- 2. Simulation Functions ---

def min_image_distance(p1, p2, box_size):
    """Calculates the minimum distance between two points with PBC."""
    delta = p1 - p2
    delta = delta - box_size * np.round(delta / box_size)
    return np.sqrt(np.sum(delta**2))

def init_positions_fcc(N_target, L, sigma):
    """Initializes positions on a square lattice to avoid overlaps."""
    positions = []
    n_side = int(np.sqrt(N_target))
    N_real = n_side * n_side
    if N_real != N_target:
        print(f"WARNING: N={N_target} is not a perfect square. Using {n_side}x{n_side} = {N_real} particles.")
    
    spacing = L / n_side
    if spacing < sigma:
        raise ValueError(f"Density too high. Spacing ({spacing:.2f}) < sigma ({sigma:.2f}).")
    
    for i in range(n_side):
        for j in range(n_side):
            positions.append(np.array([i * spacing + spacing/2, j * spacing + spacing/2]))
    
    return np.array(positions)

def monte_carlo_step(positions, L, sigma, delta_max):
    """Performs one MC-NVT move attempt for hard spheres."""
    N = len(positions)
    idx = random.randint(0, N - 1)
    
    old_pos = positions[idx].copy()
    delta_r = (np.random.rand(DIMENSIONS) - 0.5) * 2 * delta_max
    new_pos = old_pos + delta_r
    new_pos = new_pos % L
    
    overlap_found = False
    for i in range(N):
        if i == idx:
            continue
        dist = min_image_distance(new_pos, positions[i], L)
        if dist < sigma:
            overlap_found = True
            break
            
    if not overlap_found:
        positions[idx] = new_pos
        return True
    else:
        return False

def compute_rdf(positions, L, sigma, bins_count=100):
    """Calculates the Radial Distribution Function, g(r)."""
    N = len(positions)
    if N < 2:
        return np.array([]), np.array([])
    
    max_r = L / 2.0
    bins = np.linspace(0.0, max_r, bins_count + 1)
    dr = bins[1] - bins[0]
    
    distances = []
    for i in range(N):
        for j in range(i + 1, N):
            dist = min_image_distance(positions[i], positions[j], L)
            if dist <= max_r:
                distances.append(dist)
    
    hist, _ = np.histogram(distances, bins=bins)
    
    g_r = np.zeros(bins_count)
    
    # --- CORRECT g(r) NORMALIZATION ---
    # Normalize against the ideal gas pair density
    
    N_pairs_total = N * (N - 1) / 2.0
    pair_density = N_pairs_total / (L**DIMENSIONS)
    
    for i in range(bins_count):
        r_low = bins[i]
        r_high = bins[i+1]
        
        if DIMENSIONS == 2:
            shell_volume = np.pi * (r_high**2 - r_low**2)
        else: # 3D
            shell_volume = (4.0/3.0) * np.pi * (r_high**3 - r_low**3)
            
        if shell_volume > 0:
            # Ideal number of pairs in this shell
            ideal_pairs_in_shell = pair_density * shell_volume
            
            if ideal_pairs_in_shell > 0:
                 g_r[i] = hist[i] / ideal_pairs_in_shell

    # --- END OF NORMALIZATION CORRECTION ---

    r_centers = (bins[:-1] + bins[1:]) / 2.0
    return r_centers, g_r

# --- 3. Variables for Statistics and Dashboard ---
current_positions = init_positions_fcc(N, L, SIGMA)
N_REAL = len(current_positions) # Actual N based on the lattice
PHI_REAL = (N_REAL * np.pi * (SIGMA/2)**2) / L**2

print(f"Actual N Particles: {N_REAL}")
print(f"Actual Density PHI: {PHI_REAL:.4f}")

accepted_moves_count = 0
total_moves_attempted = 0
frame_count = 0

rdf_bins = 50
accumulated_g_r = np.zeros(rdf_bins)
num_rdf_samples = 0

# --- 4. Visualization Setup (Subplots) ---
fig, ax = plt.subplots(1, 2, figsize=(13, 6))

# --- Plot 1: Particles (ax[0]) ---
ax[0].set_aspect('equal')
ax[0].set_title(f"NVT Hard Sphere (phi={PHI_REAL:.2f})")
ax[0].set_xlabel("X Position")
ax[0].set_ylabel("Y Position")

# --- START VISUAL CORRECTION ---
def get_marker_size_in_points(ax, fig, L, sigma):
    """Calculates the marker size in points^2 to match sigma."""
    xlim = ax.get_xlim()
    ax_width_pixels = ax.get_window_extent().width
    
    pixels_per_unit = ax_width_pixels / (xlim[1] - xlim[0])
    
    diameter_pixels = sigma * pixels_per_unit
    
    diameter_points = diameter_pixels * (72.0 / fig.dpi)
    
    # 's' in scatter is proportional to area, roughly (diameter_points)^2
    return (diameter_points)**2

# Initialize with a temporary size
scat = ax[0].scatter(current_positions[:, 0], current_positions[:, 1], 
                     s=100, # Temporary size
                     facecolors='skyblue', edgecolors='blue', alpha=0.7)
ax[0].set_xlim(0, L)
ax[0].set_ylim(0, L)
frame_text = ax[0].text(0.02, 1.01, '', transform=ax[0].transAxes)
# --- END VISUAL CORRECTION ---

# --- Plot 2: Radial Distribution Function g(r) (ax[1]) ---
ax[1].set_title("Radial Distribution Function g(r)")
ax[1].set_xlabel("Distance r / sigma") # X-axis in units of sigma
ax[1].set_ylabel("g(r)")
g_r_line, = ax[1].plot([], [], 'r-', label='g(r) simulated')
ax[1].axhline(1.0, color='gray', linestyle='--', label='Ideal Gas g(r)=1')
ax[1].axvline(1.0, color='k', linestyle=':', label='r = sigma')
ax[1].set_xlim(0, (L / 2.0) / SIGMA)
ax[1].set_ylim(0, 2.0) # Start with Ylim=2.0 (good for phi=0.01)
ax[1].legend()

plt.tight_layout()

# --- 5. Animation / Simulation Loop ---
def update(frame):
    global current_positions, accepted_moves_count, total_moves_attempted
    global accumulated_g_r, num_rdf_samples, frame_count
    
    frame_count += 1
    
    for _ in range(N_REAL):
        total_moves_attempted += 1
        if monte_carlo_step(current_positions, L, SIGMA, DELTA_MAX):
            accepted_moves_count += 1
    
    acceptance_ratio = (accepted_moves_count / total_moves_attempted * 100) if total_moves_attempted > 0 else 0
    frame_text.set_text(f'Frame: {frame} | N: {N_REAL} | Acc. Ratio: {acceptance_ratio:.1f}%')

    # --- Update Plots ---
    scat.set_offsets(current_positions)
    
    # --- Robust marker size update ---
    marker_s = get_marker_size_in_points(ax[0], fig, L, SIGMA)
    scat.set_sizes([marker_s])
    # --- End visual update ---

    if frame % 20 == 0 and frame > 0:
        r_centers, g_r_current = compute_rdf(current_positions, L, SIGMA, rdf_bins)
        
        if len(g_r_current) > 0:
            if num_rdf_samples == 0:
                accumulated_g_r = g_r_current
            else:
                accumulated_g_r = (accumulated_g_r * num_rdf_samples + g_r_current) / (num_rdf_samples + 1)
            num_rdf_samples += 1
            
            # Remove NaNs (if bins have 0 ideal counts)
            clean_g_r = np.nan_to_num(accumulated_g_r, nan=0.0)
            
            g_r_line.set_data(r_centers / SIGMA, clean_g_r)
            
            # Adjust Y-lim dynamically, but with a minimum of 2.0
            max_g_r = np.max(clean_g_r[1:]) # Ignore the first bin
            if max_g_r > 0:
                ax[1].set_ylim(0, max(2.0, max_g_r * 1.2))

    return scat, frame_text, g_r_line,

# --- 6. Run the Animation ---
ani = animation.FuncAnimation(fig, update, frames=None,
                            interval=1,
                            blit=False, 
                            cache_frame_data=False)
plt.show()

print(f"\nSimulation (NVT Hard Sphere dashboard) complete. N={N_REAL}, Phi_real = {PHI_REAL:.4f}, L = {L:.4f}")
