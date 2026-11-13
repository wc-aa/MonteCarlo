#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Mar 30 18:16:46 2025

@author: aalbesa
"""

#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Simulación del Modelo de Ising 2D (Red Cuadrada, h=0) mediante Monte Carlo
(Algoritmo de Metropolis) y comparación con la solución analítica exacta de Onsager/Yang.

Autor: Físico Computacional Senior (Rol Simulado)
Fecha: 2023-10-27
"""

import numpy as np
import matplotlib.pyplot as plt
import random
from tqdm import tqdm  # Barra de progreso
from scipy.special import ellipk # Para la energía/Cv exacta

# --- Constantes Físicas y Parámetros de Simulación ---
kb = 1.0  # Constante de Boltzmann en unidades reducidas
J = 1.0   # Constante de acoplamiento (J>0 ferromagnético)
h = 0.0   # Campo magnético externo (FIJO A CERO para este script)

# Parámetros de la Red y Simulación
L = 20          # Tamaño lineal de la red (L x L)
N = L * L       # Número total de espines

mc_sweeps = 2000 # Número de barridos de MC por temperatura (para medición)
eq_sweeps = 50000  # Número de barridos de MC para termalización

# Rango de Temperaturas para simular
n_temps = 40 # Número de puntos de temperatura
# Incluir T bajas y un rango alrededor de Tc (~2.269)
T_min = 1.5
T_max = 3.5
temperatures = np.linspace(T_min, T_max, n_temps)

#================================================
# Funciones del Modelo de Ising 2D y Monte Carlo
#================================================

def init_spins(L):
    """Inicializa una configuración de espines aleatoria en una red L x L."""
    spins = np.random.choice([-1, 1], size=(L, L))
    return spins

def calculate_total_energy(spins, L, J):
    """Calcula la energía total de una configuración dada con PBC."""
    energy = 0.0
    for i in range(L):
        for j in range(L):
            s_ij = spins[i, j]
            # Suma sobre vecinos DERECHA y ABAJO para no contar enlaces dos veces
            neighbor_right = spins[i, (j + 1) % L]
            neighbor_down = spins[(i + 1) % L, j]
            energy += -J * s_ij * (neighbor_right + neighbor_down)
    # El campo h=0, así que no hay término de campo externo
    return energy

def calculate_total_magnetization(spins):
    """Calcula la magnetización total."""
    return np.sum(spins)

def metropolis_sweep(spins, L, J, beta):
    """Realiza un barrido completo de Monte Carlo (N intentos de flip)."""
    N = L * L
    current_energy = calculate_total_energy(spins, L, J) # Calcular energía al inicio del barrido

    for _ in range(N): # N intentos de flip
        # 1. Elegir un sitio (i, j) al azar
        i = random.randint(0, L - 1)
        j = random.randint(0, L - 1)
        s_ij = spins[i, j]

        # 2. Calcular el cambio de energía LOCAL si se invierte s_ij
        # Vecinos con PBC
        s_up = spins[(i - 1 + L) % L, j]
        s_down = spins[(i + 1) % L, j]
        s_left = spins[i, (j - 1 + L) % L]
        s_right = spins[i, (j + 1) % L]

        # delta_E = E_final - E_inicial = -E_inicial - E_inicial = -2 * E_local_inicial
        # E_local_inicial = -J * s_ij * (suma_vecinos)
        # delta_E = 2 * J * s_ij * (suma_vecinos)
        delta_E = 2.0 * J * s_ij * (s_up + s_down + s_left + s_right)

        # 3. Criterio de aceptación de Metropolis
        if delta_E < 0 or random.random() < np.exp(-beta * delta_E):
            spins[i, j] *= -1  # Invertir el espín (aceptar el cambio)
            current_energy += delta_E # Actualizar energía total eficientemente

    # Devolver la energía final del barrido (calculada eficientemente)
    return current_energy


def run_simulation_for_temp(L, J, temp, mc_sweeps, eq_sweeps):
    """
    Ejecuta la simulación MC para una temperatura dada.
    Devuelve propiedades promedio por espín: (E/N, |M|/N, Cv/N, Chi/N)
    """
    N = L * L
    spins = init_spins(L)
    if temp <= 0: return np.nan, np.nan, np.nan, np.nan
    beta = 1.0 / (kb * temp)

    # 1. Bucle de Termalización (sin medir)
    # print(f"Termalizando a T={temp:.2f}...")
    current_E = calculate_total_energy(spins, L, J) # Energía inicial
    for _ in range(eq_sweeps):
        # Realizamos el barrido pero no guardamos la energía actualizada
        # (la función la actualiza internamente para el siguiente paso)
        # O podemos guardar la energía actualizada para empezar la medición:
         current_E = metropolis_sweep(spins, L, J, beta)

    # 2. Bucle de Medición
    # print(f"Midiendo a T={temp:.2f}...")
    energy_samples = []
    magnetization_samples = []
    # Usamos la energía del último paso de termalización
    energy_samples.append(current_E)
    magnetization_samples.append(calculate_total_magnetization(spins))

    for _ in range(mc_sweeps - 1): # -1 porque ya medimos una vez
        current_E = metropolis_sweep(spins, L, J, beta)
        energy_samples.append(current_E)
        # Recalcular magnetización sólo cuando medimos
        magnetization_samples.append(calculate_total_magnetization(spins))

    # 3. Calcular promedios y fluctuaciones
    energies = np.array(energy_samples)
    magnetizations = np.array(magnetization_samples)

    # Promedios (total)
    E_avg = np.mean(energies)
    M_abs_avg = np.mean(np.abs(magnetizations)) # Magnetización espontánea (magnitud)
    M2_avg = np.mean(magnetizations**2) # Cuadrado de la magnetización (para Chi)
    E2_avg = np.mean(energies**2)

    # Calcular Calor Específico (por espín)
    # Cv / N = (<E^2> - <E>^2) / (N * kb * T^2)
    C_v_per_spin = (E2_avg - E_avg**2) / (N * kb * temp**2)

    # Calcular Susceptibilidad Magnética (por espín)
    # Chi / N = (<M^2> - <|M|>^2) / (N * kb * T) <-- Ojo! Es <M^2> - <M>^2.
    # Para h=0, <M> idealmente es 0 arriba de Tc, y +/- M0 abajo.
    # La fluctuación correcta es sobre M, no |M|.
    M_avg_for_chi = np.mean(magnetizations) # <M> puede ser cercano a 0 incluso si hay M0
    #Chi_per_spin = (M2_avg - M_avg_for_chi**2) / (N * kb * temp)
    # Alternativa: usar <M^2> - <|M|>^2 es más estable numéricamente para fluctuaciones
    # alrededor de M=0 vs M=+/-M0 en sistemas finitos.
    Chi_per_spin = (M2_avg - M_abs_avg**2) / (N * kb * temp)


    # Devolver valores promedio por espín
    return E_avg / N, M_abs_avg / N, C_v_per_spin, Chi_per_spin


#================================================
# Funciones de la Solución Analítica Exacta (2D, h=0)
#================================================

# Temperatura crítica exacta
Tc_exact = 2.0 * J / (kb * np.log(1.0 + np.sqrt(2.0)))
print(f"Temperatura crítica exacta Tc = {Tc_exact:.4f} J/kb")

def exact_magnetization(temp, Tc, kb=1.0):
    """Magnetización espontánea exacta (Yang, 1952)."""
    if temp >= Tc:
        return 0.0
    # Esta fórmula requiere beta*J, no T directamente
    # beta = 1.0 / (kb * temp)
    # K = beta * J
    # term = np.sinh(2.0 * K)
    # if term == 0: return 0.0 # Avoid division by zero if K=0 (T=inf)
    # mag = (1.0 - 1.0 / (term**4))**0.125

    # Fórmula más estable en términos de T/Tc
    # Necesitamos beta*J = K. Tc = 2J / (kb * log(1+sqrt(2))) => J/kbTc = log(1+sqrt(2))/2
    # K = J / (kb * T) = (J / kbTc) * (Tc / T) = (log(1+sqrt(2))/2) * (Tc/T)
    # sinh(2K) = sinh( log(1+sqrt(2)) * Tc/T )
    # Esta no es la forma estándar. Usemos la de sinh(2 beta J)
    if temp <= 0: return 1.0 # Saturación a T=0
    beta = 1.0 / (kb * temp)
    sinh_term = np.sinh(2.0 * beta * J)
    if sinh_term < 1.0: # sinh(2K)=1 en Tc. Para T>Tc, sinh(2K)<1.
        return 0.0
    # Evitar NaN por raíces negativas si T > Tc numéricamente
    mag_sq_8 = 1.0 - np.power(sinh_term, -4.0)
    return np.power(mag_sq_8, 0.125) if mag_sq_8 >= 0 else 0.0


def exact_energy(temp, J, kb=1.0):
    """Energía interna exacta (Onsager). Requiere SciPy."""
    if temp <= 0: return -2.0 * J # Energía de estado base (todos alineados) en 2D es -2J por sitio
    beta = 1.0 / (kb * temp)
    K = beta * J
    k_onsager = 2.0 * np.sinh(2.0 * K) / (np.cosh(2.0 * K)**2)
    # Evitar k>1 por errores numéricos muy cerca de T=0
    k_onsager = min(k_onsager, 1.0)

    # Integral elíptica completa de primera especie K(k) = ellipk(k^2)
    K_integral = ellipk(k_onsager**2)

    energy = -J * np.cosh(2.0*K)/np.sinh(2.0*K) * (1.0 + (2.0/np.pi) * (2.0 * np.tanh(2.0*K)**2 - 1.0) * K_integral)
    return energy

def exact_specific_heat(temp, J, kb=1.0):
    """Calor específico exacto (Onsager). Requiere SciPy."""
    if temp <= 0: return 0.0
    beta = 1.0 / (kb * temp)
    K = beta * J
    k_onsager = 2.0 * np.sinh(2.0 * K) / (np.cosh(2.0 * K)**2)
    # Evitar k>1 por errores numéricos muy cerca de T=0
    k_onsager = min(k_onsager, 1.0)

    # Integral elíptica completa de primera especie K(k) = ellipk(k^2)
    K_integral = ellipk(k_onsager**2)
    # Integral elíptica completa de segunda especie E(k) = ellipe(k^2)
    from scipy.special import ellipe
    E_integral = ellipe(k_onsager**2)

    # Fórmula derivada de dE/dT
    term1 = (np.cosh(2*K)/np.sinh(2*K))**2
    term2 = 2*K/np.sinh(2*K)**2 - 2*(np.tanh(2*K)**2)/K
    term3 = (2.0/np.pi) * (2*np.tanh(2*K)**2 - 1)**2

    cv = (2.0*kb/np.pi)*(K/np.tanh(2*K))**2 * ( 2*K_integral - 2*E_integral - (1-k_onsager**2)*(np.pi/2 + (2*k_onsager**2-1)*K_integral/(1-k_onsager**2)) )
    # Esta fórmula es muy compleja y propensa a errores.
    # Forma alternativa más citada:
    cv_term1 = (2.0/np.pi) * (K / np.tanh(2*K))**2
    cv_term2 = 2 * K_integral - 2 * E_integral - (1 - k_onsager**2) * (np.pi / 2 + (2 * k_onsager**2 - 1) * K_integral / (1-k_onsager**2))
    # Esta derivada parece incorrecta. Usemos la forma más simple relacionada con E y K:
    # C/k = (2/pi) * (beta*J / tanh(2*beta*J))^2 * [ 2*K_1(k) - 2*E_1(k) - (1-k^2)(pi/2 + (2k^2-1)K_1(k)/(1-k^2)) ] # Incorrecta
    
    # Fórmula estándar (ver Huang, Stat Mech, Eq. 16.60 after derivation):
    const = 2.0 * kb / np.pi * (K * np.cosh(2*K) / np.sinh(2*K))**2
    log_term = np.log(1.0 / np.abs(k_onsager-1.0)) # Aproximación cerca de Tc
    # La fórmula completa es más compleja
    # C/Nkb = (2/pi) * (K*coth(2K))^2 * [ 2*K1 - 2*E1 - (1-k'^2)*(pi/2 + (2k'^2-1)*K1)/(k'^2)]
    # where k' = 2 tanh^2(K)-1, K1=ellipk(k^2), E1=ellipe(k^2)
    # Esto se vuelve muy complicado. Usaremos una aproximación numérica o
    # la derivada numérica de la energía exacta si fuera necesario.
    
    # DERIVADA NUMÉRICA DE LA ENERGÍA EXACTA (más robusto):
    delta_T = 1e-5 * temp
    E_plus = exact_energy(temp + delta_T, J, kb)
    E_minus = exact_energy(temp - delta_T, J, kb)
    cv_numeric = (E_plus - E_minus) / (2.0 * delta_T)
    return cv_numeric


# Nota: No hay solución exacta simple para Chi en 2D. No la compararemos analíticamente.

#================================================
# Ejecución Principal y Gráficos
#================================================

if __name__ == "__main__":

    print(f"Iniciando simulación del Modelo de Ising 2D")
    print(f"Parámetros: L={L} (N={N}), J={J}, MC Sweeps={mc_sweeps}, Eq Sweeps={eq_sweeps}")

    # Almacenar resultados de la simulación
    sim_E = np.zeros(n_temps)
    sim_M = np.zeros(n_temps)
    sim_Cv = np.zeros(n_temps)
    sim_Chi = np.zeros(n_temps)

    # Almacenar resultados analíticos
    ana_E = np.zeros(n_temps)
    ana_M = np.zeros(n_temps)
    ana_Cv = np.zeros(n_temps)
    # ana_Chi no se calcula

    # Bucle sobre las temperaturas
    for i, T in enumerate(tqdm(temperatures, desc="Simulando Temperaturas")):
        # Ejecutar simulación
        sim_E[i], sim_M[i], sim_Cv[i], sim_Chi[i] = run_simulation_for_temp(L, J, T, mc_sweeps, eq_sweeps)

        # Calcular soluciones analíticas (h=0)
        ana_E[i] = exact_energy(T, J, kb)
        ana_M[i] = exact_magnetization(T, Tc_exact, kb)
        ana_Cv[i] = exact_specific_heat(T, J, kb)
        # ana_Chi no se calcula

    print("Simulación completada.")

    # --- Generación de Gráficos ---
    print("Generando gráficos...")
    plt.style.use('ggplot') # Estilo de gráfico

    fig, axes = plt.subplots(2, 2, figsize=(13, 11))
    fig.suptitle(f'Modelo de Ising 2D (L={L}, J={J}, h=0)', fontsize=16)
    temp_norm = temperatures / J # Eje X normalizado

    # Temperatura crítica normalizada
    Tc_norm = Tc_exact / J

    # Gráfico 1: Energía Interna
    ax = axes[0, 0]
    ax.plot(temp_norm, sim_E / J, 'o', markersize=5, label=f'Simulación MC (L={L})')
    ax.plot(temp_norm, ana_E / J, '-', linewidth=2, label='Solución Exacta (Onsager)')
    ax.axvline(Tc_norm, color='grey', linestyle='--', label=f'$T_c/J \\approx {Tc_norm:.3f}$')
    ax.set_xlabel('Temperatura ($k_B T / J$)')
    ax.set_ylabel('Energía Interna ($E/NJ$)')
    ax.set_title('Energía Interna por Espín')
    ax.legend()
    ax.grid(True)

    # Gráfico 2: Magnetización
    ax = axes[0, 1]
    ax.plot(temp_norm, sim_M, 'o', markersize=5, label=f'Simulación MC (|M|, L={L})')
    ax.plot(temp_norm, ana_M, '-', linewidth=2, label='Solución Exacta ($M_0$, Yang)')
    ax.axvline(Tc_norm, color='grey', linestyle='--', label=f'$T_c/J \\approx {Tc_norm:.3f}$')
    ax.set_xlabel('Temperatura ($k_B T / J$)')
    ax.set_ylabel('Magnetización ($|M|/N$)')
    ax.set_title('Magnetización Absoluta por Espín')
    ax.set_ylim(-0.1, 1.1)
    ax.legend()
    ax.grid(True)

    # Gráfico 3: Calor Específico
    ax = axes[1, 0]
    ax.plot(temp_norm, sim_Cv / kb, 'o', markersize=5, label=f'Simulación MC (L={L})')
    ax.plot(temp_norm, ana_Cv / kb, '-', linewidth=2, label='Solución Exacta (Onsager)')
    ax.axvline(Tc_norm, color='grey', linestyle='--', label=f'$T_c/J \\approx {Tc_norm:.3f}$')
    ax.set_xlabel('Temperatura ($k_B T / J$)')
    ax.set_ylabel('Calor Específico ($C_v / N k_B$)')
    ax.set_title('Calor Específico por Espín')
    # ylim puede necesitar ajuste si la divergencia es muy fuerte o el ruido es alto
    max_cv_sim = np.max(sim_Cv[np.isfinite(sim_Cv)]) / kb if np.any(np.isfinite(sim_Cv)) else 1
    max_cv_ana = np.max(ana_Cv[np.isfinite(ana_Cv)]) / kb if np.any(np.isfinite(ana_Cv)) else 1
    #ax.set_ylim(0, max(max_cv_sim, max_cv_ana) * 1.1)
    ax.legend()
    ax.grid(True)

    # Gráfico 4: Susceptibilidad Magnética
    ax = axes[1, 1]
    ax.plot(temp_norm, sim_Chi * J / kb, 'o', markersize=5, label=f'Simulación MC (L={L})')
    # No hay curva analítica simple para Chi
    ax.axvline(Tc_norm, color='grey', linestyle='--', label=f'$T_c/J \\approx {Tc_norm:.3f}$')
    ax.set_xlabel('Temperatura ($k_B T / J$)')
    ax.set_ylabel('Susceptibilidad ($\chi J / N k_B$)')
    ax.set_title('Susceptibilidad Magnética por Espín')
    # ylim puede necesitar ajuste
    max_chi_sim = np.max(sim_Chi[np.isfinite(sim_Chi)]) * J / kb if np.any(np.isfinite(sim_Chi)) else 1
    #ax.set_ylim(0, max_chi_sim * 1.1)
    ax.legend()
    ax.grid(True)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95]) # Ajustar layout para título general
    plt.savefig(f'ising2d_L{L}_comparison.png')
    print(f"Gráficos guardados como ising2d_L{L}_comparison.png")
    plt.show() # Mostrar gráficos en pantalla si es posible