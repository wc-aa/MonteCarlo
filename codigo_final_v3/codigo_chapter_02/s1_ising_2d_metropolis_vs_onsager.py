#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Mar 30 18:16:46 2025

@author: aalbesa, translated to English by AI + cwexler
"""

#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Simulation of the 2D Ising Model (Square Lattice, h=0) using Monte Carlo
(Metropolis Algorithm) and comparison with the exact analytical solution of Onsager/Yang.

Author: Senior Computational Physicist (Simulated Role)
Date: 2023-10-27 + 2025-07-14
"""

import numpy as np
import matplotlib.pyplot as plt
import random
from tqdm import tqdm  # Progress bar
from scipy.special import ellipk, ellipe # For exact energy/Cv

# --- Physical Constants and Simulation Parameters ---
kb = 1.0  # Boltzmann constant in reduced units
J = 1.0   # Coupling constant (J>0 ferromagnetic)
h = 0.0   # External magnetic field (FIXED TO ZERO for this script)

# Lattice and Simulation Parameters
L = 20    # Linear size of the lattice (L x L)
N = L * L # Total number of spins

mc_sweeps = 200  # Number of MC sweeps per temperature (for measurement)
eq_sweeps = 500  # Number of MC sweeps for thermalization

# Temperature Range to simulate
n_temps = 40 # Number of temperature points
# Include low T and a range around Tc (~2.269)
T_min = 1.5
T_max = 3.5
temperatures = np.linspace(T_min, T_max, n_temps)

#================================================
# 2D Ising Model and Monte Carlo Functions
#================================================

def init_spins(L):
    """Initializes a random spin configuration on an L x L lattice."""
    spins = np.random.choice([-1, 1], size=(L, L))
    return spins

def calculate_total_energy(spins, L, J):
    """Calculates the total energy of a given configuration with PBC."""
    energy = 0.0
    for i in range(L):
        for j in range(L):
            s_ij = spins[i, j]
            # Sum over RIGHT and DOWN neighbors to avoid double counting bonds
            neighbor_right = spins[i, (j + 1) % L]
            neighbor_down = spins[(i + 1) % L, j]
            energy += -J * s_ij * (neighbor_right + neighbor_down)
    # Field h=0, so no external field term
    return energy

def calculate_total_magnetization(spins):
    """Calculates the total magnetization."""
    return np.sum(spins)

def metropolis_sweep(spins, L, J, beta):
    """Performs a full Monte Carlo sweep (N flip attempts)."""
    N = L * L
    current_energy = calculate_total_energy(spins, L, J) # Calculate energy at start of sweep

    for _ in range(N): # N flip attempts
        # 1. Choose a random site (i, j)
        i = random.randint(0, L - 1)
        j = random.randint(0, L - 1)
        s_ij = spins[i, j]

        # 2. Calculate the LOCAL energy change if s_ij is flipped
        # Neighbors with PBC
        s_up = spins[(i - 1 + L) % L, j]
        s_down = spins[(i + 1) % L, j]
        s_left = spins[i, (j - 1 + L) % L]
        s_right = spins[i, (j + 1) % L]

        # delta_E = E_final - E_initial = -E_initial - E_initial = -2 * E_local_initial
        # E_local_initial = -J * s_ij * (sum_neighbors)
        # delta_E = 2 * J * s_ij * (sum_neighbors)
        delta_E = 2.0 * J * s_ij * (s_up + s_down + s_left + s_right)

        # 3. Metropolis acceptance criterion
        if delta_E < 0 or random.random() < np.exp(-beta * delta_E):
            spins[i, j] *= -1  # Flip the spin (accept the change)
            current_energy += delta_E # Update total energy efficiently

    # Return the final energy of the sweep (calculated efficiently)
    return current_energy


def run_simulation_for_temp(L, J, temp, mc_sweeps, eq_sweeps):
    """
    Runs the MC simulation for a given temperature.
    Returns average properties per spin: (E/N, |M|/N, Cv/N, Chi/N)
    """
    N = L * L
    spins = init_spins(L)
    if temp <= 0: return np.nan, np.nan, np.nan, np.nan
    beta = 1.0 / (kb * temp)

    # 1. Thermalization Loop (no measurement)
    # print(f"Thermalizing at T={temp:.2f}...")
    current_E = calculate_total_energy(spins, L, J) # Initial energy
    for _ in range(eq_sweeps):
        # We perform the sweep but don't save the updated energy
        # (the function updates it internally for the next step)
        # Or we can save the updated energy to start the measurement:
        current_E = metropolis_sweep(spins, L, J, beta)

    # 2. Measurement Loop
    # print(f"Measuring at T={temp:.2f}...")
    energy_samples = []
    magnetization_samples = []
    # Use the energy from the last thermalization step
    energy_samples.append(current_E)
    magnetization_samples.append(calculate_total_magnetization(spins))

    for _ in range(mc_sweeps - 1): # -1 because we already measured once
        current_E = metropolis_sweep(spins, L, J, beta)
        energy_samples.append(current_E)
        # Recalculate magnetization only when measuring
        magnetization_samples.append(calculate_total_magnetization(spins))

    # 3. Calculate averages and fluctuations
    energies = np.array(energy_samples)
    magnetizations = np.array(magnetization_samples)

    # Averages (total)
    E_avg = np.mean(energies)
    M_abs_avg = np.mean(np.abs(magnetizations)) # Spontaneous magnetization (magnitude)
    M2_avg = np.mean(magnetizations**2) # Magnetization squared (for Chi)
    E2_avg = np.mean(energies**2)

    # Calculate Specific Heat (per spin)
    # Cv / N = (<E^2> - <E>^2) / (N * kb * T^2)
    C_v_per_spin = (E2_avg - E_avg**2) / (N * kb * temp**2)

    # Calculate Magnetic Susceptibility (per spin)
    # Chi / N = (<M^2> - <|M|>^2) / (N * kb * T) <-- Careful! It's <M^2> - <M>^2.
    # For h=0, <M> is ideally 0 above Tc, and +/- M0 below.
    # The correct fluctuation is over M, not |M|.
    M_avg_for_chi = np.mean(magnetizations) # <M> can be close to 0 even if M0 exists
    #Chi_per_spin = (M2_avg - M_avg_for_chi**2) / (N * kb * temp)
    # Alternative: using <M^2> - <|M|>^2 is numerically more stable for fluctuations
    # around M=0 vs M=+/-M0 in finite systems.
    Chi_per_spin = (M2_avg - M_abs_avg**2) / (N * kb * temp)


    # Return average values per spin
    return E_avg / N, M_abs_avg / N, C_v_per_spin, Chi_per_spin


#================================================
# Exact Analytical Solution Functions (2D, h=0)
#================================================

# Exact critical temperature
Tc_exact = 2.0 * J / (kb * np.log(1.0 + np.sqrt(2.0)))
print(f"Exact critical temperature Tc = {Tc_exact:.4f} J/kb")

def exact_magnetization(temp, Tc, kb=1.0):
    """Exact spontaneous magnetization (Yang, 1952)."""
    if temp >= Tc:
        return 0.0
    if temp <= 0: return 1.0 # Saturation at T=0
    
    beta = 1.0 / (kb * temp)
    sinh_term = np.sinh(2.0 * beta * J)
    if sinh_term < 1.0: # sinh(2K)=1 at Tc. For T>Tc, sinh(2K)<1.
        return 0.0
    # Avoid NaN from negative roots if T > Tc numerically
    mag_sq_8 = 1.0 - np.power(sinh_term, -4.0)
    return np.power(mag_sq_8, 0.125) if mag_sq_8 >= 0 else 0.0


def exact_energy(temp, J, kb=1.0):
    """Exact internal energy (Onsager). Requires SciPy."""
    if temp <= 0: return -2.0 * J # Ground state energy (all aligned) in 2D is -2J per site
    beta = 1.0 / (kb * temp)
    K = beta * J
    k_onsager = 2.0 * np.sinh(2.0 * K) / (np.cosh(2.0 * K)**2)
    # Avoid k>1 due to numerical errors very close to T=0
    k_onsager = min(k_onsager, 1.0)

    # Complete elliptic integral of the first kind K(k) = ellipk(k^2)
    K_integral = ellipk(k_onsager**2)

    energy = -J * np.cosh(2.0*K)/np.sinh(2.0*K) * (1.0 + (2.0/np.pi) * (2.0 * np.tanh(2.0*K)**2 - 1.0) * K_integral)
    return energy

def exact_specific_heat(temp, J, kb=1.0):
    """Exact specific heat (Onsager). Requires SciPy."""
    if temp <= 0: return 0.0
    beta = 1.0 / (kb * temp)
    K = beta * J
    k_onsager = 2.0 * np.sinh(2.0 * K) / (np.cosh(2.0 * K)**2)
    # Avoid k>1 due to numerical errors very close to T=0
    k_onsager = min(k_onsager, 1.0)

    # Complete elliptic integral of the first kind K(k) = ellipk(k^2)
    K_integral = ellipk(k_onsager**2)
    # Complete elliptic integral of the second kind E(k) = ellipe(k^2)
    E_integral = ellipe(k_onsager**2)

    # Standard formula (see Huang, Stat Mech, Eq. 16.60 after derivation):
    # This formula is very complex and prone to errors if implemented directly from scratch.
    # A more robust approach for numerical comparison is often a numerical derivative
    # of the exact energy, especially for functions with singularities.
    
    # NUMERICAL DERIVATIVE OF THE EXACT ENERGY (more robust):
    delta_T = 1e-5 * temp
    if temp - delta_T <= 0: # Handle low temperatures near 0 for derivative
        delta_T = temp / 2.0
        if delta_T == 0: return 0.0 # Avoid infinite loop at T=0
        
    E_plus = exact_energy(temp + delta_T, J, kb)
    E_minus = exact_energy(temp - delta_T, J, kb)
    cv_numeric = (E_plus - E_minus) / (2.0 * delta_T)
    return cv_numeric


# Note: There is no simple exact solution for Chi in 2D. We will not compare it analytically.

#================================================
# Main Execution and Plotting
#================================================

if __name__ == "__main__":

    print(f"Starting 2D Ising Model simulation")
    print(f"Parameters: L={L} (N={N}), J={J}, MC Sweeps={mc_sweeps}, Eq Sweeps={eq_sweeps}")

    # Store simulation results
    sim_E = np.zeros(n_temps)
    sim_M = np.zeros(n_temps)
    sim_Cv = np.zeros(n_temps)
    sim_Chi = np.zeros(n_temps)

    # Store analytical results
    ana_E = np.zeros(n_temps)
    ana_M = np.zeros(n_temps)
    ana_Cv = np.zeros(n_temps)
    # ana_Chi is not calculated

    # Loop over temperatures
    for i, T in enumerate(tqdm(temperatures, desc="Simulating Temperatures")):
        # Run simulation
        sim_E[i], sim_M[i], sim_Cv[i], sim_Chi[i] = run_simulation_for_temp(L, J, T, mc_sweeps, eq_sweeps)

        # Calculate analytical solutions (h=0)
        ana_E[i] = exact_energy(T, J, kb)
        ana_M[i] = exact_magnetization(T, Tc_exact, kb)
        ana_Cv[i] = exact_specific_heat(T, J, kb)
        # ana_Chi is not calculated

    print("Simulation completed.")

    # --- Plot Generation ---
    print("Generating plots...")
    plt.style.use('ggplot') # Plot style

    fig, axes = plt.subplots(2, 2, figsize=(13, 11))
    fig.suptitle(f'2D Ising Model (L={L}, J={J}, h=0)', fontsize=16)
    temp_norm = temperatures / J # Normalized X-axis

    # Normalized critical temperature
    Tc_norm = Tc_exact / J

    # Plot 1: Internal Energy
    ax = axes[0, 0]
    ax.plot(temp_norm, sim_E / J, 'o', markersize=5, label=f'MC Simulation (L={L})')
    ax.plot(temp_norm, ana_E / J, '-', linewidth=2, label='Exact Solution (Onsager)')
    ax.axvline(Tc_norm, color='grey', linestyle='--', label=f'$T_c/J \\approx {Tc_norm:.3f}$')
    ax.set_xlabel('Temperature ($k_B T / J$)')
    ax.set_ylabel('Internal Energy ($E/NJ$)')
    ax.set_title('Internal Energy per Spin')
    ax.legend()
    ax.grid(True)

    # Plot 2: Magnetization
    ax = axes[0, 1]
    ax.plot(temp_norm, sim_M, 'o', markersize=5, label=f'MC Simulation (|M|, L={L})')
    ax.plot(temp_norm, ana_M, '-', linewidth=2, label='Exact Solution ($M_0$, Yang)')
    ax.axvline(Tc_norm, color='grey', linestyle='--', label=f'$T_c/J \\approx {Tc_norm:.3f}$')
    ax.set_xlabel('Temperature ($k_B T / J$)')
    ax.set_ylabel('Magnetization ($|M|/N$)')
    ax.set_title('Absolute Magnetization per Spin')
    ax.set_ylim(-0.1, 1.1)
    ax.legend()
    ax.grid(True)

    # Plot 3: Specific Heat
    ax = axes[1, 0]
    ax.plot(temp_norm, sim_Cv / kb, 'o', markersize=5, label=f'MC Simulation (L={L})')
    ax.plot(temp_norm, ana_Cv / kb, '-', linewidth=2, label='Exact Solution (Onsager)')
    ax.axvline(Tc_norm, color='grey', linestyle='--', label=f'$T_c/J \\approx {Tc_norm:.3f}$')
    ax.set_xlabel('Temperature ($k_B T / J$)')
    ax.set_ylabel('Specific Heat ($C_v / N k_B$)')
    ax.set_title('Specific Heat per Spin')
    # ylim may need adjustment if divergence is very strong or noise is high
    max_cv_sim = np.max(sim_Cv[np.isfinite(sim_Cv)]) / kb if np.any(np.isfinite(sim_Cv)) else 1
    max_cv_ana = np.max(ana_Cv[np.isfinite(ana_Cv)]) / kb if np.any(np.isfinite(ana_Cv)) else 1
    #ax.set_ylim(0, max(max_cv_sim, max_cv_ana) * 1.1)
    ax.legend()
    ax.grid(True)

    # Plot 4: Magnetic Susceptibility
    ax = axes[1, 1]
    ax.plot(temp_norm, sim_Chi * J / kb, 'o', markersize=5, label=f'MC Simulation (L={L})')
    # No simple analytical curve for Chi
    ax.axvline(Tc_norm, color='grey', linestyle='--', label=f'$T_c/J \\approx {Tc_norm:.3f}$')
    ax.set_xlabel('Temperature ($k_B T / J$)')
    ax.set_ylabel(r'Susceptibility ($\chi J / N k_B$)')
    ax.set_title('Magnetic Susceptibility per Spin')
    # ylim may need adjustment
    max_chi_sim = np.max(sim_Chi[np.isfinite(sim_Chi)]) * J / kb if np.any(np.isfinite(sim_Chi)) else 1
    #ax.set_ylim(0, max_chi_sim * 1.1)
    ax.legend()
    ax.grid(True)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95]) # Adjust layout for general title
    plt.savefig(f'ising2d_L{L}_comparison.png')
    print(f"Plots saved as ising2d_L{L}_comparison.png")
    plt.show() # Show plots on screen if possible
  
