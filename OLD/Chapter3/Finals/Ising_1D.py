# -*- coding: utf-8 -*-
"""
1D Ising Model Simulation using Monte Carlo (Metropolis Algorithm)
with external field h and comparison against the exact analytical solution.

APPLIED CORRECTIONS AND OPTIMIZATIONS:
  1. Corrected thermalization: now uses N attempts per step (same as measurement).
  2. Vectorized calculate_energy using NumPy (np.roll).
  3. Removed dead variables (accepted_count, total_delta_E).
  4. Consistent use of np.random instead of Python's built-in random.
  5. Pre-computed Metropolis exponent lookup table to avoid np.exp at each step.
  6. Corrected comments (PBC, T=0 limit).
  7. Validation for J<0 in the analytical T=0 limit.
"""

import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

# --- Physical Constants (reduced units) ---
kb = 1.0
J  = 1.0   # J > 0: ferromagnetic

# --- Simulation Parameters ---
N        = 150
h        = 0.0
mc_steps = 15000
eq_steps = 3000

n_temps      = 60
T_min        = 0.1
T_max        = 6.0
temperatures = np.linspace(T_min, T_max, n_temps)


# ================================================
# Ising Model Functions
# ================================================

def initialize_spins(N: int) -> np.ndarray:
    """Random initial configuration of ±1 spins."""
    return np.random.choice([-1, 1], size=N)


def calculate_energy(spins: np.ndarray, J: float, h: float) -> float:
    """
    Vectorized total energy with periodic boundary conditions (PBC).
    Uses np.roll to get right neighbors without Python loops.
    """
    interaction = -J * np.sum(spins * np.roll(spins, -1))  # PBC via roll
    field       = -h * np.sum(spins)
    return interaction + field


def calculate_magnetization(spins: np.ndarray) -> float:
    """Total magnetization."""
    return float(np.sum(spins))


def build_exp_table(beta: float, J: float, h: float) -> dict:
    """
    Pre-computes possible values for exp(-beta * delta_E).
    delta_E = 2 * s_i * (J*(s_left + s_right) + h)
    s_i ∈ {-1,+1}, (s_left + s_right) ∈ {-2, 0, +2}  →  6 unique delta_E > 0 values.
    Only delta_E > 0 cases are stored (≤ 0 are always accepted).
    """
    table = {}
    for s_i in (-1, 1):
        for neighbor_sum in (-2, 0, 2):
            dE = 2.0 * s_i * (J * neighbor_sum + h)
            if dE > 0:
                table[(s_i, neighbor_sum)] = np.exp(-beta * dE)
    return table


def metropolis_sweep(spins: np.ndarray, N: int, J: float, h: float,
                     beta: float, exp_table: dict) -> float:
    """
    Performs a Monte Carlo sweep consisting of N random flip attempts.
    Returns the total accepted energy change during the sweep.
    Uses the pre-computed exponent lookup table for speed.
    """
    total_dE = 0.0
    indices  = np.random.randint(0, N, size=N)  # N vectorized random indices

    for idx in indices:
        s_i          = spins[idx]
        neighbor_sum = int(spins[(idx - 1) % N] + spins[(idx + 1) % N])
        dE           = 2.0 * s_i * (J * neighbor_sum + h)

        if dE <= 0 or np.random.random() < exp_table.get((s_i, neighbor_sum), np.exp(-beta * dE)):
            spins[idx] *= -1
            total_dE   += dE

    return total_dE


def run_simulation(N: int, J: float, h: float, temp: float,
                   mc_steps: int, eq_steps: int):
    """
    Executes the MC simulation for a given temperature.
    Returns per-spin averages: (E/N, M/N, Cv/N, Chi/N).
    """
    if temp <= 0:
        return np.nan, np.nan, np.nan, np.nan

    beta      = 1.0 / (kb * temp)
    spins     = initialize_spins(N)
    exp_table = build_exp_table(beta, J, h)
    current_E = calculate_energy(spins, J, h)

    # 1. Equilibration/Thermalization: eq_steps sweeps of N attempts each
    for _ in range(eq_steps):
        dE         = metropolis_sweep(spins, N, J, h, beta, exp_table)
        current_E += dE

    # 2. Measurement: mc_steps sweeps
    energy_samples        = np.empty(mc_steps)
    magnetization_samples = np.empty(mc_steps)

    for step in range(mc_steps):
        dE         = metropolis_sweep(spins, N, J, h, beta, exp_table)
        current_E += dE
        energy_samples[step]        = current_E
        magnetization_samples[step] = calculate_magnetization(spins)

    # 3. Averages and fluctuations
    E_avg  = energy_samples.mean()
    M_avg  = magnetization_samples.mean()
    E2_avg = (energy_samples**2).mean()
    M2_avg = (magnetization_samples**2).mean()

    C_v_per_spin  = (E2_avg - E_avg**2) / (N * kb * temp**2)
    Chi_per_spin  = (M2_avg - M_avg**2) / (N * kb * temp)

    return E_avg / N, M_avg / N, C_v_per_spin, Chi_per_spin


# ================================================
# Exact Analytical Solution (1D, general h)
# ================================================

def get_analytical_lambda_plus(J, h, temp, kb=1.0):
    beta         = 1.0 / (kb * temp)
    term_B_sqrt  = np.sqrt(np.exp(2*beta*J) * np.sinh(beta*h)**2 + np.exp(-2*beta*J))
    lambda_plus  = np.exp(beta*J) * np.cosh(beta*h) + term_B_sqrt
    return lambda_plus, beta, term_B_sqrt


def analytical_energy_h(J, h, temp, kb=1.0):
    if temp <= 0:
        # T→0 Limit: all spins align with h (if h≠0) or with J (if h=0, J>0)
        return (-J - abs(h)) if J > 0 else (J - abs(h))

    lambda_plus, beta, term_B_sqrt = get_analytical_lambda_plus(J, h, temp, kb)
    if lambda_plus == 0 or term_B_sqrt == 0:
        return np.nan

    dA_dbeta      = J * np.exp(beta*J) * np.cosh(beta*h) + h * np.exp(beta*J) * np.sinh(beta*h)
    dB_dbeta      = (2*J * np.exp(2*beta*J) * np.sinh(beta*h)**2
                     + np.exp(2*beta*J) * 2 * np.sinh(beta*h) * h * np.cosh(beta*h)
                     - 2*J * np.exp(-2*beta*J))
    dlambda_dbeta = dA_dbeta + dB_dbeta / (2.0 * term_B_sqrt)
    return -(1.0 / lambda_plus) * dlambda_dbeta


def analytical_magnetization_h(J, h, temp, kb=1.0):
    if temp <= 0:
        return float(np.sign(h)) if h != 0 else 0.0
    if h == 0.0:
        return 0.0

    beta        = 1.0 / (kb * temp)
    sinh_bh     = np.sinh(beta * h)
    exp_m4bj    = np.exp(-4.0 * beta * J)
    denominator = np.sqrt(sinh_bh**2 + exp_m4bj)
    return sinh_bh / denominator if denominator != 0 else float(np.sign(h))


def analytical_susceptibility_h(J, h, temp, kb=1.0):
    if temp <= 0:
        return np.inf

    beta             = 1.0 / (kb * temp)
    cosh_bh          = np.cosh(beta * h)
    sinh_bh_sq       = np.sinh(beta * h)**2
    exp_m4bj         = np.exp(-4.0 * beta * J)
    denominator_base = sinh_bh_sq + exp_m4bj

    if denominator_base <= 0:
        return np.inf if h == 0 else 0.0

    return (beta * cosh_bh * exp_m4bj) / (denominator_base**1.5)


def analytical_specific_heat_h(J, h, temp, kb=1.0):
    """Exact specific heat for h=0. Returns NaN if h≠0 (tedious algebraic derivative)."""
    if h != 0:
        return np.nan
    if temp <= 0:
        return 0.0

    beta      = 1.0 / (kb * temp)
    cosh_term = np.cosh(beta * J)
    return kb * (beta * J)**2 / cosh_term**2


# ================================================
# Main Execution
# ================================================

if __name__ == "__main__":

    print(f"1D Ising Model | N={N}, J={J}, h={h}, mc_steps={mc_steps}, eq_steps={eq_steps}")

    sim_E   = np.zeros(n_temps)
    sim_M   = np.zeros(n_temps)
    sim_Cv  = np.zeros(n_temps)
    sim_Chi = np.zeros(n_temps)

    ana_E   = np.zeros(n_temps)
    ana_M   = np.zeros(n_temps)
    ana_Cv  = np.zeros(n_temps)
    ana_Chi = np.zeros(n_temps)

    for i, T in enumerate(tqdm(temperatures, desc="Simulating")):
        sim_E[i], sim_M[i], sim_Cv[i], sim_Chi[i] = run_simulation(N, J, h, T, mc_steps, eq_steps)
        ana_E[i]   = analytical_energy_h(J, h, T, kb)
        ana_M[i]   = analytical_magnetization_h(J, h, T, kb)
        ana_Cv[i]  = analytical_specific_heat_h(J, h, T, kb)
        ana_Chi[i] = analytical_susceptibility_h(J, h, T, kb)

    print("Simulation completed. Generating plots...")

    plt.style.use('ggplot')
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle(f'1D Ising Model (N={N}, J={J}, h={h})', fontsize=16)

    # Energy
    ax = axes[0, 0]
    ax.plot(temperatures, sim_E, 'o', markersize=4, label='MC Simulation')
    ax.plot(temperatures, ana_E, '-', linewidth=2,  label='Exact Solution')
    ax.set_xlabel('$k_B T / J$'); ax.set_ylabel('$E / NJ$')
    ax.set_title('Internal Energy per Spin'); ax.legend(); ax.grid(True)

    # Magnetization
    ax = axes[0, 1]
    ax.plot(temperatures, sim_M, 'o', markersize=4, label='MC Simulation')
    ax.plot(temperatures, ana_M, '-', linewidth=2,  label='Exact Solution')
    ax.set_xlabel('$k_B T / J$'); ax.set_ylabel('$M / N$')
    ax.set_title('Magnetization per Spin'); ax.legend(); ax.grid(True)

    # Specific Heat
    ax = axes[1, 0]
    ax.plot(temperatures, sim_Cv, 'o', markersize=4, label='MC Simulation')
    if h == 0:
        ax.plot(temperatures, ana_Cv, '-', linewidth=2, label='Exact Solution (h=0)')
    ax.set_xlabel('$k_B T / J$'); ax.set_ylabel('$C_v / N k_B$')
    ax.set_title('Specific Heat per Spin'); ax.legend(); ax.grid(True)

    # Susceptibility
    ax = axes[1, 1]
    ax.plot(temperatures, sim_Chi, 'o', markersize=4, label='MC Simulation')
    ax.plot(temperatures, ana_Chi, '-', linewidth=2,  label='Exact Solution')
    ax.set_xlabel('$k_B T / J$'); ax.set_ylabel(r'$\chi J / N$')
    ax.set_title('Magnetic Susceptibility per Spin'); ax.legend(); ax.grid(True)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    output_file = f'ising1d_N{N}_h{h}.png'
    plt.savefig(output_file, dpi=150)
    print(f"Plot saved: {output_file}")
    plt.show()
