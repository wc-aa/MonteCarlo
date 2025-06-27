#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Mar 30 20:13:30 2025

@author: aalbesa
"""

#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Simulación de un Gas de Esferas Duras 3D en el Ensamble Gran Canónico (muVT)
mediante Monte Carlo.

Este script simula partículas esféricas duras (diámetro sigma) en una caja
cúbica de volumen V, a temperatura T y potencial químico mu (representado
por la actividad Z). El número de partículas N fluctúa mediante intentos
de inserción/eliminación, respetando la exclusión de volumen.
Se compara el número promedio de partículas con el valor teórico del gas ideal
para la misma actividad.

Autor: Físico Computacional Experto (Rol Simulado)
Fecha: 2023-10-29
"""

import numpy as np
import matplotlib.pyplot as plt
import random
import math
import time
from tqdm import tqdm # Barra de progreso
from scipy.stats import poisson # Para comparar con distribución de Poisson
from scipy.spatial.distance import pdist, squareform # Para g(r)

# --- Constantes Físicas (unidades SI) ---
P_ref = 501325.0           # Presión de referencia para calcular Z, Pascales (1 atm)
T = 100.0                  # Temperatura, Kelvin
kb = 1.380649e-23          # Constante de Boltzmann, J/K
R = 8.314                  # Constante de los gases, J/(mol·K)
Na = 6.022e23              # Número de Avogadro

# --- Parámetros del Sistema ---
L = 10e-9                 # Lado de la caja cúbica, m (3.5 nm)
V = L**3                   # Volumen de la celda, m^3
DIAMETRO_ESFERA = 0.34e-9  # Diámetro sigma (ej. Argón), m
RADIO_ESFERA = DIAMETRO_ESFERA / 2.0
VOL_ESFERA = (4./3.) * np.pi * RADIO_ESFERA**3
DIM = 3 # Dimensiones

# --- Cálculo de la Actividad Z ---
def calcular_actividad(P, V, T, kb_const):
    """Calcula la actividad Z como el número ideal de partículas N_ideal = PV/kbT."""
    N_ideal = (P * V) / (kb_const * T)
    # Z = N_ideal es una elección común, representa z*V/lambda^3 aprox.
    # Físicamente Z=exp(beta*mu)*V/lambda^3, pero esta definición es operacionalmente útil.
    return N_ideal

activity_param = calcular_actividad(P_ref, V, T, kb) # Z

# --- Parámetros de Simulación ---
n_steps = 200000   # Número total de pasos de Monte Carlo (intentos crear/destruir/mover)
eq_fraction = 0.3  # Fracción de pasos para equilibrio
move_probability = 0.8 # Probabilidad de intentar mover vs crear/destruir
                       # Aumentar si la aceptación de creación/destrucción es baja
delta_max_move = 0.1 * DIAMETRO_ESFERA # Max desplazamiento para movimiento NVT

# Parámetros para g(r) (opcional)
calc_g_r = True
dr_g_r = 0.02 * DIAMETRO_ESFERA
r_max_g_r = L / 2.0
n_bins_g_r = int(r_max_g_r / dr_g_r) if calc_g_r else 0

# Semilla aleatoria
SEMILLA_ALEATORIA = 42
random.seed(SEMILLA_ALEATORIA)
np.random.seed(SEMILLA_ALEATORIA)

# --- Estructura de Datos del Sistema ---
positions = [] # Lista de arrays numpy [x, y, z]

# --- Funciones Auxiliares y de PBC ---

def distancia_min_imagen_pbc(dr, box_L):
    """Aplica la convención de imagen mínima para un vector de diferencias dr."""
    return dr - box_L * np.rint(dr / box_L)

def verificar_solapamiento_unica(pos_nueva, indice_ignorar, current_positions, box_L, diametro_sq):
    """Verifica si 'pos_nueva' solapa con alguna partícula existente (excepto indice_ignorar)."""
    if not current_positions: # Si no hay otras partículas
        return False
    pos_array = np.array(current_positions)
    if indice_ignorar is not None: # Si es un movimiento, ignorar la propia partícula
         mask = np.arange(len(pos_array)) != indice_ignorar
         if not np.any(mask): return False # Solo hay una partícula
         other_positions = pos_array[mask]
    else: # Si es una inserción, comprobar con todas
         other_positions = pos_array

    if other_positions.shape[0] == 0: # No hay otras partículas que comprobar
        return False

    distancias_sq = np.sum(distancia_min_imagen_pbc(pos_nueva - other_positions, box_L)**2, axis=1)
    return np.any(distancias_sq < diametro_sq)

def add_particle(box_L):
    """Genera posición e intenta añadir partícula si no hay solapamiento."""
    global positions
    diametro_sq = DIAMETRO_ESFERA**2
    intentos_max = 100 # Intentos para encontrar un hueco
    for _ in range(intentos_max):
        pos_intento = np.random.uniform(0.0, box_L, size=DIM)
        if not verificar_solapamiento_unica(pos_intento, None, positions, box_L, diametro_sq):
            positions.append(pos_intento)
            return True # Partícula añadida con éxito
    return False # No se encontró hueco

def remove_particle(index):
    """Elimina la partícula en el índice especificado."""
    global positions
    if not positions or index < 0 or index >= len(positions): return
    last_idx = len(positions) - 1
    if index != last_idx:
        positions[index] = positions[last_idx]
    positions.pop()

def mover_particula_hs(delta_max):
    """Intenta mover una partícula aleatoria (paso NVT dentro de GCMC)."""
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


# --- Funciones del Algoritmo GCMC Esferas Duras ---

def trial_create_hs(N, box_L, activity_param):
    """
    Intenta la creación de una partícula para esferas duras.
    Acepta con prob min(1, Z / (N+1)) * SOLO SI NO HAY SOLAPAMIENTO *.
    Devuelve True si se creó, False si no.
    """
    # Factor de aceptación termodinámico
    prob_acc_thermo = activity_param / (N + 1.0)
    acceptance_ratio_thermo = min(1.0, prob_acc_thermo)

    # Solo proceder si la parte termodinámica podría aceptarse
    if random.random() < acceptance_ratio_thermo:
        # Ahora intentar colocarla geométricamente
        if add_particle(box_L): # add_particle ya verifica solapamiento
            return True # Aceptado termodinámica Y geométricamente
        else:
            return False # Aceptado termodinámicamente pero no cabe
    else:
        return False # Rechazado termodinámicamente

def trial_destroy_hs(N, activity_param):
    """
    Intenta la destrucción de una partícula aleatoria para esferas duras.
    Acepta con probabilidad min(1, N / Z). No hay chequeo de energía.
    Devuelve True si se eliminó, False si no.
    """
    if N == 0: return False

    # Factor de aceptación termodinámico
    prob_acc_thermo = N / activity_param
    acceptance_ratio_thermo = min(1.0, prob_acc_thermo)

    if random.random() < acceptance_ratio_thermo:
        idx_to_remove = random.randint(0, N - 1)
        remove_particle(idx_to_remove)
        return True
    else:
        return False

# --- Función Principal de Simulación ---

def run_simulation_gcmc_hs(box_L, activity_param, diametro,
                           n_steps, eq_fraction, move_prob, delta_move):
    """Ejecuta la simulación GCMC completa para esferas duras."""
    global positions
    positions = [] # Iniciar vacío

    print("Iniciando simulación muVT para Esferas Duras...")
    print(f"Volumen V = {box_L**3:.3e} m^3, L = {box_L:.3e} m")
    print(f"Temperatura T = {T:.1f} K")
    print(f"Actividad Z = <N>_ideal = {activity_param:.2f}")
    print(f"Diámetro Esfera sigma = {diametro:.3e} m")
    print(f"Pasos MC = {n_steps}")

    n_eq_steps = int(n_steps * eq_fraction)
    n_prod_steps = n_steps - n_eq_steps

    N_history = []       # Guarda N en cada paso de producción
    n_create_attempts, n_create_accepted = 0, 0
    n_destroy_attempts, n_destroy_accepted = 0, 0
    n_move_attempts, n_move_accepted = 0, 0

    if calc_g_r:
        g_r_sum = np.zeros(n_bins_g_r)
        n_g_r_samples = 0
        radii_g_r = np.linspace(dr_g_r/2.0, r_max_g_r - dr_g_r/2.0, n_bins_g_r)

    start_time = time.time()

    # Bucle principal de MC
    for step in tqdm(range(n_steps), desc="Pasos GCMC HS"):
        current_N = len(positions)

        # Elegir tipo de movimiento
        rand_choice = random.random()

        if rand_choice < move_prob:
            # Intento de Mover Partícula (NVT-like step)
            n_move_attempts += 1
            if mover_particula_hs(delta_move):
                n_move_accepted += 1
        elif rand_choice < move_prob + (1.0 - move_prob) / 2.0:
             # Intento de Creación
             n_create_attempts += 1
             if trial_create_hs(current_N, box_L, activity_param):
                 n_create_accepted += 1
        else:
             # Intento de Destrucción
             n_destroy_attempts += 1
             if trial_destroy_hs(current_N, activity_param):
                 n_destroy_accepted += 1

        # Registrar N y g(r) después del paso de equilibrio
        if step >= n_eq_steps:
            N_history.append(len(positions))
            if calc_g_r and step % (n_steps // 1000 + 1) == 0: # Muestrear g(r) ~1000 veces
                if len(positions) >= 2:
                    _, g_r_current = calcular_g_r_hs(np.array(positions), L, len(positions), diametro, r_max_g_r, n_bins_g_r)
                    g_r_sum += g_r_current
                    n_g_r_samples += 1


    end_time = time.time()
    tiempo_total = end_time - start_time

    print(f"Simulación completada en {tiempo_total:.2f} segundos.")

    # Calcular estadísticas
    N_history_np = np.array(N_history)
    N_avg = np.mean(N_history_np) if N_history else 0
    N_std = np.std(N_history_np) if N_history else 0
    eta_avg = N_avg * VOL_ESFERA / V # Fracción de empaquetamiento promedio
    rho_avg = N_avg / V # Densidad numérica promedio

    acc_rate_create = (n_create_accepted / n_create_attempts * 100
                       if n_create_attempts > 0 else 0)
    acc_rate_destroy = (n_destroy_accepted / n_destroy_attempts * 100
                        if n_destroy_attempts > 0 else 0)
    acc_rate_move = (n_move_accepted / n_move_attempts * 100
                    if n_move_attempts > 0 else 0)

    g_r_avg = g_r_sum / n_g_r_samples if calc_g_r and n_g_r_samples > 0 else np.zeros(n_bins_g_r)

    print("\n--- Resultados de la Simulación (Esferas Duras) ---")
    print(f"Número promedio <N>_sim = {N_avg:.3f}")
    print(f"Número 'ideal' (Actividad Z) = {activity_param:.3f}")
    print(f"Densidad promedio rho_sim = {rho_avg:.3e} m^-3")
    print(f"Fracción empaquetamiento eta_sim = {eta_avg:.4f}")
    print(f"Desviación estándar N, sigma_N = {N_std:.3f}")
    # Comparación con Poisson NO es válida para esferas duras (solo para gas ideal)
    print(f"Tasa aceptación creación: {acc_rate_create:.2f}%")
    print(f"Tasa aceptación destrucción: {acc_rate_destroy:.2f}%")
    print(f"Tasa aceptación movimiento: {acc_rate_move:.2f}%")

    return N_history_np, N_avg, N_std, np.array(positions), radii_g_r if calc_g_r else None, g_r_avg if calc_g_r else None

# --- Funciones de Visualización (Adaptadas) ---

# Necesitamos la función calcular_g_r_hs que es idéntica a calcular_g_r del script NVT
def calcular_g_r_hs(posiciones, L, N, diametro, r_max, n_bins):
    """Calcula la función de distribución radial g(r) para esferas duras."""
    # Reutilizar la función del script NVT
    # (asegurarse de que usa las funciones de distancia correctas)
    if N < 2: return np.zeros(n_bins), np.zeros(n_bins)

    rho_global = N / (L**DIM)
    dr = r_max / n_bins
    radii = np.linspace(dr/2.0, r_max - dr/2.0, n_bins) # Centros de los bins
    g_r_hist = np.zeros(n_bins)

    dist_sq_matrix = squareform(pdist(posiciones, metric=lambda u, v: np.sum(distancia_min_imagen_pbc(u-v, L)**2)))
    np.fill_diagonal(dist_sq_matrix, np.inf)
    dist_matrix = np.sqrt(dist_sq_matrix)

    hist, bin_edges = np.histogram(dist_matrix[dist_matrix < r_max], bins=n_bins, range=(0, r_max))

    for i in range(n_bins):
        r_lower = bin_edges[i]
        r_upper = bin_edges[i+1]
        if DIM == 3:
            vol_capa = (4.0/3.0) * np.pi * (r_upper**3 - r_lower**3)
        elif DIM == 2:
            vol_capa = np.pi * (r_upper**2 - r_lower**2)
        else: vol_capa = 2.0 * dr

        n_ideal = rho_global * vol_capa
        if n_ideal > 1e-9:
             g_r_hist[i] = hist[i] / (N * n_ideal)

    return radii, g_r_hist


def plot_results_gcmc_hs(N_history, N_avg, N_std, N_ideal,
                         positions, box_L, radii, g_r):
    """Genera gráficos de los resultados."""
    print("Generando gráficos...")
    plt.style.use('seaborn-v0_8-darkgrid')

    # Figura 1: Evolución Temporal de N
    fig1, ax1 = plt.subplots(figsize=(10, 5))
    steps_prod = np.arange(len(N_history))
    ax1.plot(steps_prod, N_history, '-', lw=0.5, alpha=0.7, label='N(paso)')
    ax1.axhline(N_avg, color='r', linestyle='-', lw=2, label=f'<N>_sim = {N_avg:.2f}')
    ax1.axhline(N_ideal, color='g', linestyle='--', lw=2, label=f'Z=<N>_ideal = {N_ideal:.2f}')
    ax1.set_xlabel('Paso de Monte Carlo (Producción)')
    ax1.set_ylabel('Número de Partículas (N)')
    ax1.set_title('Evolución del Número de Partículas (GCMC Esferas Duras)')
    ax1.legend()
    ax1.grid(True)
    plt.tight_layout()
    plt.savefig('gcmc_hs_N_vs_step.png', dpi=300)

    # Figura 2: Histograma de N
    fig2, ax2 = plt.subplots(figsize=(8, 6))
    min_N, max_N = int(np.min(N_history)) if N_history.size > 0 else 0, int(np.max(N_history)) if N_history.size > 0 else 1
    bins = np.arange(min_N, max_N + 2) - 0.5
    counts, edges, patches = ax2.hist(N_history, bins=bins, density=True, alpha=0.7, label='Distribución N (Sim.)')
    # Comparación con Poisson no es correcta para HS
    # if N_avg > 0:
    #    x_poisson = np.arange(min_N, max_N + 1)
    #    poisson_pmf = poisson.pmf(x_poisson, N_avg)
    #    ax2.plot(x_poisson, poisson_pmf, 'ro-', lw=2, label=f'Poisson($\lambda$={N_avg:.2f})')
    ax2.axvline(N_avg, color='r', linestyle='-', lw=2, label=f'<N>_sim = {N_avg:.2f}')
    ax2.set_xlabel('Número de Partículas (N)')
    ax2.set_ylabel('Probabilidad P(N)')
    ax2.set_title('Histograma del Número de Partículas')
    ax2.legend()
    ax2.grid(True)
    plt.tight_layout()
    plt.savefig('gcmc_hs_N_histogram.png', dpi=300)

    # Figura 3: Función g(r) (si se calculó)
    if calc_g_r and radii is not None and g_r is not None and radii.size > 0:
         fig3, ax3 = plt.subplots(figsize=(8, 6))
         ax3.plot(radii / DIAMETRO_ESFERA, g_r, 'o-', markersize=4, linewidth=1.5, label='g(r) Simulación MC')
         ax3.axhline(1.0, color='grey', linestyle='--', label='Gas Ideal (g(r)=1)')
         ax3.axvline(1.0, color='black', linestyle=':', label='Contacto (r=$\sigma$)')
         ax3.set_xlabel('Distancia Normalizada ($r / \sigma$)')
         ax3.set_ylabel('Función de Distribución Radial $g(r)$')
         ax3.set_title(f'g(r) Esferas Duras GCMC (<N>={N_avg:.1f}, $\eta$={N_avg*VOL_ESFERA/V:.3f})')
         ax3.set_xlim(0, r_max_g_r / DIAMETRO_ESFERA)
         ax3.set_ylim(bottom=0)
         ax3.legend()
         ax3.grid(True)
         plt.tight_layout()
         plt.savefig('gcmc_hs_g_r.png', dpi=300)

    # Figura 4: Configuración Final 3D (Opcional)
    if positions.shape[0] > 0 and DIM == 3:
        fig4 = plt.figure(figsize=(8, 8))
        ax4 = fig4.add_subplot(111, projection='3d')
        ax4.scatter(positions[:, 0], positions[:, 1], positions[:, 2], s=20, alpha=0.7)
        ax4.set_xlim(0, box_L); ax4.set_ylim(0, box_L); ax4.set_zlim(0, box_L)
        ax4.set_xlabel('X (m)'); ax4.set_ylabel('Y (m)'); ax4.set_zlabel('Z (m)')
        ax4.set_title(f'Configuración Final GCMC HS (N={positions.shape[0]})')
        plt.tight_layout()
        plt.savefig('gcmc_hs_final_config.png', dpi=300)

    print("Gráficos generados y guardados como .png")
    plt.show()


# --- Ejecución Principal ---
if __name__ == "__main__":
    # Ejecutar la simulación
    N_hist, N_prom, N_stdev, pos_fin, radii_fin, g_r_fin = run_simulation_gcmc_hs(
        L, activity_param, DIAMETRO_ESFERA, n_steps, eq_fraction,
        move_probability, delta_max_move
    )

    # Graficar los resultados si hay datos de producción
    if N_hist.size > 0:
        plot_results_gcmc_hs(N_hist, N_prom, N_stdev, activity_param,
                           pos_fin, L, radii_fin, g_r_fin)
    else:
        print("No se generaron datos de producción para graficar.")