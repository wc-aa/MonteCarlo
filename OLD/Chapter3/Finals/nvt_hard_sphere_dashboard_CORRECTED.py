# -*- coding: utf-8 -*-
"""
nvt_hard_sphere_FINAL_RIGOROUS_EN.py

MC-NVT Hard Spheres — Maximum thermodynamic rigor and SIMD optimization.
- Branchless JIT compilation (fastmath=True, math.floor).
- NVT finite-size correction for the g(r) asymptote.
- Strict statistical amnesia post-equilibration.
- IDE-safe: caching disabled to prevent locator errors in interactive kernels.
"""

import math
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation

# Attempt JIT compilation; transparent fallback if Numba is unavailable
try:
    from numba import njit
    NUMBA_AVAILABLE = True
except ImportError:
    NUMBA_AVAILABLE = False
    def njit(*args, **kwargs):
        return lambda f: f

# ---------------------------------------------------------------------------
# 1. Simulation Parameters
# ---------------------------------------------------------------------------
N        = 100
SIGMA    = 1.0
SIGMA_SQ = SIGMA ** 2
PHI      = 0.50

L         = np.sqrt(N * np.pi * (SIGMA / 2) ** 2 / PHI)
DELTA_MAX = 0.1 * SIGMA

SWEEPS_PER_FRAME     = 50   # MCMC sweeps executed before each GUI redraw
EQUILIBRATION_FRAMES = 20   # Frames discarded to destroy initial state memory
SAMPLE_INTERVAL      = 2    # Cadence for g(r) sampling (post-equilibration)

print(f"Numba JIT: {'ACTIVE (AVX/SIMD)' if NUMBA_AVAILABLE else 'INACTIVE'}")
print(f"N={N}, PHI={PHI:.3f}, L={L:.4f}, DELTA_MAX={DELTA_MAX:.4f}")

# ---------------------------------------------------------------------------
# 2. Initialization
# ---------------------------------------------------------------------------
def init_positions_square(N_target, box_L, sigma):
    n_side  = int(np.sqrt(N_target))
    spacing = box_L / n_side
    if spacing < sigma:
        raise ValueError("Density too high for square lattice initialization.")
    xs = np.arange(n_side) * spacing + spacing / 2
    gx, gy = np.meshgrid(xs, xs)
    return np.column_stack([gx.ravel(), gy.ravel()])

# ---------------------------------------------------------------------------
# 3. MCMC Engine (C/SIMD Optimized)
# ---------------------------------------------------------------------------
@njit(fastmath=True)  # cache=True removed to prevent IDE/IPython locator errors
def _sweep_numba_optimized(positions, box_L, sigma_sq, indices, deltas):
    """
    Compiled scalar inner loop.
    Uses math.floor to avoid conditional branching, enabling SIMD vectorization.
    """
    N_part   = positions.shape[0]
    accepted = 0
    
    for k in range(N_part):
        idx = indices[k]
        x0 = positions[idx, 0] + deltas[k, 0]
        y0 = positions[idx, 1] + deltas[k, 1]
        
        # Periodic Boundary Conditions (PBC)
        x0 = x0 % box_L
        y0 = y0 % box_L

        overlap = False
        for i in range(N_part):
            if i == idx:
                continue
            dx = x0 - positions[i, 0]
            dy = y0 - positions[i, 1]
            
            # Branchless minimum image convention (SIMD-friendly)
            dx -= box_L * math.floor((dx / box_L) + 0.5)
            dy -= box_L * math.floor((dy / box_L) + 0.5)
            
            if dx * dx + dy * dy < sigma_sq:
                overlap = True
                break

        if not overlap:
            positions[idx, 0] = x0
            positions[idx, 1] = y0
            accepted += 1

    return accepted

def _sweep_numpy_fallback(positions, box_L, sigma_sq, indices, deltas):
    """Fallback if Numba is not installed."""
    N_part   = positions.shape[0]
    accepted = 0
    for k in range(N_part):
        idx     = indices[k]
        new_pos = (positions[idx] + deltas[k]) % box_L
        diff    = new_pos - positions
        diff   -= box_L * np.round(diff / box_L)
        dist_sq = diff[:, 0] ** 2 + diff[:, 1] ** 2
        dist_sq[idx] = np.inf
        if dist_sq.min() >= sigma_sq:
            positions[idx] = new_pos
            accepted += 1
    return accepted

def mc_sweep(positions, box_L, sigma_sq, delta_max):
    N_part  = positions.shape[0]
    indices = np.random.randint(0, N_part, size=N_part)
    deltas  = (np.random.rand(N_part, 2) - 0.5) * 2.0 * delta_max
    if NUMBA_AVAILABLE:
        return _sweep_numba_optimized(positions, box_L, sigma_sq, indices, deltas)
    return _sweep_numpy_fallback(positions, box_L, sigma_sq, indices, deltas)

# ---------------------------------------------------------------------------
# 4. Statistical Analysis: g(r) with NVT correction
# ---------------------------------------------------------------------------
_i_idx, _j_idx, _rdf_bins_edges = None, None, None

def _init_rdf_workspace(N_part, box_L, bins_count=50):
    global _i_idx, _j_idx, _rdf_bins_edges
    _i_idx, _j_idx  = np.triu_indices(N_part, k=1)
    _rdf_bins_edges = np.linspace(0.0, box_L / 2.0, bins_count + 1)

def compute_rdf_rigorous(positions, box_L, bins_count=50):
    N_part = positions.shape[0]
    max_r  = box_L / 2.0

    diff  = positions[:, np.newaxis, :] - positions[np.newaxis, :, :]
    diff -= box_L * np.round(diff / box_L)
    dists = np.sqrt((diff ** 2).sum(axis=-1))

    d_pair = dists[_i_idx, _j_idx]
    hist, _ = np.histogram(d_pair[d_pair <= max_r], bins=_rdf_bins_edges)

    # Standard macroscopic ensemble normalization
    rho = N_part / (box_L ** 2)
    shell_areas = np.pi * (_rdf_bins_edges[1:] ** 2 - _rdf_bins_edges[:-1] ** 2)
    ideal_pairs_macroscopic = (N_part / 2.0) * rho * shell_areas

    g_r = np.divide(hist.astype(float), ideal_pairs_macroscopic,
                    out=np.zeros(bins_count), where=ideal_pairs_macroscopic > 0)
    
    # Strict Lebowitz finite-size correction for NVT Ensemble
    correction_factor = N_part / (N_part - 1.0)
    g_r *= correction_factor

    r_centers = (_rdf_bins_edges[:-1] + _rdf_bins_edges[1:]) / 2.0
    return r_centers, g_r

# ---------------------------------------------------------------------------
# 5. System State
# ---------------------------------------------------------------------------
current_positions = init_positions_square(N, L, SIGMA)
N_REAL            = len(current_positions)
PHI_REAL          = N_REAL * np.pi * (SIGMA / 2) ** 2 / L ** 2

_init_rdf_workspace(N_REAL, L)

if NUMBA_AVAILABLE:
    print("Pre-compiling Numba JIT (Warm-up)...")
    _dummy = current_positions.copy()
    _idx   = np.zeros(N_REAL, dtype=int)
    _dlt   = np.zeros((N_REAL, 2))
    _sweep_numba_optimized(_dummy, L, SIGMA_SQ, _idx, _dlt)
    print("Warm-up complete.")

accepted_total  = 0
attempted_total = 0
rdf_bins        = 50
accumulated_g_r = np.zeros(rdf_bins)
num_rdf_samples = 0

# ---------------------------------------------------------------------------
# 6. Graphical Interface (Dashboard)
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(13, 6))

ax[0].set_aspect('equal')
ax[0].set_title(f"MCMC Hard Spheres (φ={PHI_REAL:.2f})")
ax[0].set_xlabel("X"); ax[0].set_ylabel("Y")
ax[0].set_xlim(0, L);  ax[0].set_ylim(0, L)

def marker_size(ax_obj, fig_obj, sig):
    w_px = ax_obj.get_window_extent().width
    ppu  = w_px / (ax_obj.get_xlim()[1] - ax_obj.get_xlim()[0])
    return (sig * ppu * 72.0 / fig_obj.dpi) ** 2

scat       = ax[0].scatter(current_positions[:, 0], current_positions[:, 1],
                           s=100, facecolors='skyblue', edgecolors='blue', alpha=0.7)
frame_text = ax[0].text(0.02, 1.01, '', transform=ax[0].transAxes)

ax[1].set_title("Radial Distribution Function g(r) [NVT Corrected]")
ax[1].set_xlabel("r / σ"); ax[1].set_ylabel("g(r)")
g_r_line, = ax[1].plot([], [], 'r-', label='Average g(r)')
ax[1].axhline(1.0, color='gray', linestyle='--', label='Ideal Gas / Thermod. Lim.')
ax[1].axvline(1.0, color='k',    linestyle=':',  label='Contact (r=σ)')
ax[1].set_xlim(0, (L / 2.0) / SIGMA)
ax[1].set_ylim(0, 3.0)
ax[1].legend()

state_text = ax[1].text(0.02, 0.95, 'Status: Initializing...',
                         transform=ax[1].transAxes, color='red', weight='bold')

plt.tight_layout()

# ---------------------------------------------------------------------------
# 7. Main Animation Loop
# ---------------------------------------------------------------------------
def update(frame):
    global accepted_total, attempted_total, accumulated_g_r, num_rdf_samples

    for _ in range(SWEEPS_PER_FRAME):
        acc = mc_sweep(current_positions, L, SIGMA_SQ, DELTA_MAX)
        accepted_total  += acc
        attempted_total += N_REAL

    # --- STATISTICAL AMNESIA (Thermodynamic Reset) ---
    if frame == EQUILIBRATION_FRAMES:
        accepted_total  = 0
        attempted_total = 0
        accumulated_g_r.fill(0.0)
        num_rdf_samples = 0

    ratio = (accepted_total / attempted_total * 100) if attempted_total > 0 else 0.0

    if frame < EQUILIBRATION_FRAMES:
        state_text.set_text(f"Status: EQUILIBRATING ({frame}/{EQUILIBRATION_FRAMES})")
        state_text.set_color('red')
    else:
        state_text.set_text(f"Status: SAMPLING (n={num_rdf_samples})")
        state_text.set_color('green')

    frame_text.set_text(f"Frame: {frame} | True Acc. Rate: {ratio:.1f}%")

    scat.set_offsets(current_positions)
    scat.set_sizes([marker_size(ax[0], fig, SIGMA)])

    # Rigorous sampling
    if frame >= EQUILIBRATION_FRAMES and frame % SAMPLE_INTERVAL == 0:
        r_c, g_r = compute_rdf_rigorous(current_positions, L, rdf_bins)
        if num_rdf_samples == 0:
            accumulated_g_r[:] = g_r
        else:
            accumulated_g_r[:] = (accumulated_g_r * num_rdf_samples + g_r) / (num_rdf_samples + 1)
        
        num_rdf_samples += 1
        cg = np.nan_to_num(accumulated_g_r)
        g_r_line.set_data(r_c / SIGMA, cg)
        
        mx = cg[1:].max() if cg[1:].size else 0
        if mx > 0:
            ax[1].set_ylim(0, max(3.0, mx * 1.2))

    return scat, frame_text, g_r_line, state_text

ani = animation.FuncAnimation(fig, update, frames=None,
                               interval=1, blit=False,
                               cache_frame_data=False)
plt.show()
