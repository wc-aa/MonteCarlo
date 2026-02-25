# -*- coding: utf-8 -*-
"""
2D Ising Model Simulation (Square Lattice) using Monte Carlo
(Metropolis Algorithm) - RED/BLACK CHECKERBOARD OPTIMIZATION

CORRECCIONES Y OPTIMIZACIONES ACUMULADAS:
  1. Balance detallado: neighbor_sum recalculado dentro del loop de sublattices.
  2. Bug de magnetización: delta_M calculado con espines ORIGINALES antes del flip.
  3. Máscaras checkerboard pre-calculadas una sola vez fuera del barrido.
  4. Energía y magnetización trackeadas incrementalmente O(1) por barrido.
  5. Metropolis completamente vectorizado: np.exp(-beta * np.maximum(dE, 0)).
     np.maximum clampea dE<=0 a 0 → exp(0)=1.0 → aceptación 100% sin ramas.
  6. .copy() eliminado: current_M se suma ANTES del flip, evitando millones
     de llamadas a malloc/free en la ruta caliente.
  7. RNG moderno PCG64 (np.random.default_rng()): mejores garantías estadísticas
     contra correlaciones de largo alcance, más rápido en arrays vectorizados.
  8. Re-anclaje periódico (cada 1000 barridos): recalcula E y M exactos desde
     cero para purgar deriva de punto flotante acumulada. En la fase de medición
     el re-anclaje ocurre DESPUÉS de guardar la muestra para no introducir
     discontinuidades estadísticas en el ensemble.
"""

import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from scipy.special import ellipk

# --- Physical Constants & Parameters ---
kb = 1.0
J  = 1.0
h  = 0.0

L         = 100
N         = L * L
mc_sweeps = 10000
eq_sweeps = 5000

n_temps      = 40
T_min        = 1.5
T_max        = 3.5
temperatures = np.linspace(T_min, T_max, n_temps)

# RNG moderno PCG64: mejor estadística y más rápido en arrays que Mersenne Twister
rng = np.random.default_rng()

Tc_exact = 2.0 * J / (kb * np.log(1.0 + np.sqrt(2.0)))
print(f"Exact Tc = {Tc_exact:.4f} J/kb")


# ================================================
# Lattice Pre-computations
# ================================================

def build_checkerboard_masks(L: int) -> tuple:
    """Boolean masks for Red/Black sublattices. Computed once per simulation."""
    x, y      = np.indices((L, L))
    mask_even = (x + y) % 2 == 0
    return mask_even, ~mask_even





# ================================================
# Core Simulation Functions
# ================================================

def init_spins(L: int) -> np.ndarray:
    """Random initial ±1 spin configuration."""
    return rng.choice([-1, 1], size=(L, L))


def calculate_observables_global(spins: np.ndarray, J: float, h: float) -> tuple:
    """
    O(N) energy and magnetization. Used only once per temperature to initialize
    current_E and current_M before incremental tracking begins.
    """
    interaction = -J * np.sum(spins * (np.roll(spins, -1, axis=0) +
                                        np.roll(spins, -1, axis=1)))
    field       = -h * np.sum(spins)
    return float(interaction + field), float(np.sum(spins))


def metropolis_sweep_checkerboard(spins: np.ndarray, beta: float, J: float, h: float,
                                   mask_even: np.ndarray, mask_odd: np.ndarray,
                                   current_E: float, current_M: float) -> tuple:
    """
    Optimized Checkerboard MC sweep.

    Correctness:
    - neighbors recalculated inside the loop (detailed balance preserved).
    - current_M updated BEFORE *= -1: no .copy() needed, original values intact.

    Performance:
    - Sublattice extraction: operations only on N/2 active sites.
    - np.exp(-beta * np.maximum(dE, 0)): fully vectorized Metropolis, pure C/SIMD.
    - PCG64 RNG: faster and statistically superior to legacy Mersenne Twister.
    - No .copy(): eliminates millions of malloc/free calls in the hot loop.
    """
    for mask in [mask_even, mask_odd]:
        neighbors = (np.roll(spins,  1, axis=0) + np.roll(spins, -1, axis=0) +
                     np.roll(spins,  1, axis=1) + np.roll(spins, -1, axis=1))

        active_spins     = spins[mask]
        active_neighbors = neighbors[mask]

        dE_active   = 2.0 * active_spins * (J * active_neighbors + h)
        flip_prob   = np.exp(-beta * np.maximum(dE_active, 0.0))
        rand_vals   = rng.random(len(active_spins))
        flip_intent = rand_vals < flip_prob

        if flip_intent.any():
            # Update E and M BEFORE flipping — active_spins[flip_intent] still original
            current_E += np.sum(dE_active[flip_intent])
            current_M -= 2.0 * np.sum(active_spins[flip_intent])  # no .copy() needed

            active_spins[flip_intent] *= -1
            spins[mask] = active_spins

    return current_E, current_M


def run_simulation_for_temp(L: int, J: float, h: float, temp: float,
                             mc_sweeps: int, eq_sweeps: int,
                             mask_even: np.ndarray, mask_odd: np.ndarray) -> tuple:
    """
    NVT simulation for a single temperature point.
    Returns ensemble-averaged intensive properties: (E/N, |M|/N, Cv/N, Chi/N).
    """
    if temp <= 0:
        return np.nan, np.nan, np.nan, np.nan

    beta                  = 1.0 / (kb * temp)
    spins                 = init_spins(L)
    current_E, current_M  = calculate_observables_global(spins, J, h)

    # 1. Thermalization with periodic reanchoring (float drift prevention)
    for step in range(eq_sweeps):
        current_E, current_M = metropolis_sweep_checkerboard(
            spins, beta, J, h, mask_even, mask_odd, current_E, current_M)
        if step % 1000 == 0:
            current_E, current_M = calculate_observables_global(spins, J, h)

    # 2. Measurement (O(1) sampling per sweep)
    energy_samples        = np.empty(mc_sweeps)
    magnetization_samples = np.empty(mc_sweeps)

    for step in range(mc_sweeps):
        current_E, current_M = metropolis_sweep_checkerboard(
            spins, beta, J, h, mask_even, mask_odd, current_E, current_M)

        # Sample BEFORE reanchoring: avoids discontinuities in the statistical ensemble
        energy_samples[step]        = current_E
        magnetization_samples[step] = current_M

        if step % 1000 == 0:
            current_E, current_M = calculate_observables_global(spins, J, h)

    # 3. Thermodynamic averages and fluctuations
    N_total   = float(L * L)
    E_avg     = energy_samples.mean()
    M_abs_avg = np.abs(magnetization_samples).mean()
    E2_avg    = (energy_samples**2).mean()
    M2_avg    = (magnetization_samples**2).mean()

    C_v_per_spin = (E2_avg - E_avg**2)     / (N_total * kb * temp**2)
    Chi_per_spin = (M2_avg - M_abs_avg**2) / (N_total * kb * temp)

    return E_avg / N_total, M_abs_avg / N_total, C_v_per_spin, Chi_per_spin


# ================================================
# Exact Analytical Solutions (Onsager/Yang)
# ================================================

def exact_magnetization(temp: float, Tc: float, kb: float = 1.0) -> float:
    if temp >= Tc: return 0.0
    if temp <= 0:  return 1.0
    beta      = 1.0 / (kb * temp)
    sinh_term = np.sinh(2.0 * beta * J)
    if sinh_term < 1.0: return 0.0
    val = 1.0 - np.power(sinh_term, -4.0)
    return float(np.power(val, 0.125)) if val >= 0 else 0.0


def exact_energy(temp: float, J: float, kb: float = 1.0) -> float:
    if temp <= 0: return -2.0 * J
    beta      = 1.0 / (kb * temp)
    K         = beta * J
    k_onsager = min(2.0 * np.sinh(2*K) / np.cosh(2*K)**2, 1.0)
    K_int     = ellipk(k_onsager**2)
    return float(
        -J * (np.cosh(2*K) / np.sinh(2*K)) *
        (1.0 + (2.0/np.pi) * (2.0 * np.tanh(2*K)**2 - 1.0) * K_int)
    )


def exact_specific_heat(temp: float, J: float, kb: float = 1.0) -> float:
    if temp <= 0: return 0.0
    dT = 1e-5 * temp
    return (exact_energy(temp + dT, J, kb) - exact_energy(temp - dT, J, kb)) / (2.0 * dT)


# ================================================
# Main Execution
# ================================================

if __name__ == "__main__":
    print(f"2D Ising Checkerboard | L={L}, J={J}, h={h}, eq={eq_sweeps}, mc={mc_sweeps}")

    mask_even, mask_odd = build_checkerboard_masks(L)

    sim_E, sim_M, sim_Cv, sim_Chi = (np.zeros(n_temps) for _ in range(4))
    ana_E, ana_M, ana_Cv          = (np.zeros(n_temps) for _ in range(3))

    for i, T in enumerate(tqdm(temperatures, desc="Simulating")):
        sim_E[i], sim_M[i], sim_Cv[i], sim_Chi[i] = run_simulation_for_temp(
            L, J, h, T, mc_sweeps, eq_sweeps, mask_even, mask_odd)
        ana_E[i]  = exact_energy(T, J, kb)
        ana_M[i]  = exact_magnetization(T, Tc_exact, kb)
        ana_Cv[i] = exact_specific_heat(T, J, kb)

    print("Generating plots...")
    plt.style.use('ggplot')
    fig, axes = plt.subplots(2, 2, figsize=(13, 11))
    fig.suptitle(f'2D Ising — Checkerboard (L={L}, J={J}, h={h})', fontsize=16)

    temp_norm = temperatures / J
    Tc_norm   = Tc_exact / J
    vline_kw  = dict(color='grey', linestyle='--', label=f'$T_c/J \\approx {Tc_norm:.3f}$')

    ax = axes[0, 0]
    ax.plot(temp_norm, sim_E / J, 'o', ms=5, label=f'MC (L={L})')
    ax.plot(temp_norm, ana_E / J, '-', lw=2, label='Exact (Onsager)')
    ax.axvline(Tc_norm, **vline_kw)
    ax.set(xlabel='$k_B T / J$', ylabel='$E / NJ$', title='Internal Energy')
    ax.legend(); ax.grid(True)

    ax = axes[0, 1]
    ax.plot(temp_norm, sim_M, 'o', ms=5, label=f'MC ($|M|$, L={L})')
    ax.plot(temp_norm, ana_M, '-', lw=2, label='Exact (Yang)')
    ax.axvline(Tc_norm, **vline_kw)
    ax.set(xlabel='$k_B T / J$', ylabel='$|M| / N$', title='Absolute Magnetization')
    ax.set_ylim(-0.1, 1.1); ax.legend(); ax.grid(True)

    ax = axes[1, 0]
    ax.plot(temp_norm, sim_Cv / kb, 'o', ms=5, label=f'MC (L={L})')
    ax.plot(temp_norm, ana_Cv / kb, '-', lw=2, label='Exact (Onsager deriv.)')
    ax.axvline(Tc_norm, **vline_kw)
    ax.set(xlabel='$k_B T / J$', ylabel='$C_v / N k_B$', title='Specific Heat')
    ax.legend(); ax.grid(True)

    ax = axes[1, 1]
    ax.plot(temp_norm, sim_Chi * J / kb, 'o', ms=5, label=f'MC (L={L})')
    ax.axvline(Tc_norm, **vline_kw)
    ax.set(xlabel='$k_B T / J$', ylabel=r'$\chi J / N k_B$', title='Magnetic Susceptibility')
    ax.legend(); ax.grid(True)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    output = f'ising2d_checkerboard_L{L}.png'
    plt.savefig(output, dpi=150)
    print(f"Saved: {output}")
    plt.show()
