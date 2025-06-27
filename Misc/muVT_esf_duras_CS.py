#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Simulación de un Gas de Esferas Duras 3D en el Ensamble Gran Canónico (muVT)
mediante Monte Carlo. (Versión con Actividad Estimada por CS y Inicialización NpT)

Este script simula partículas esféricas duras (diámetro sigma) en una caja
cúbica de volumen V, a temperatura T. El potencial químico mu se fija
implícitamente a través de un parámetro de actividad Z, estimado usando
la ecuación de estado de Carnahan-Starling para alcanzar una fracción de
empaquetamiento objetivo <eta>. El número de partículas N fluctúa mediante
intentos de inserción/eliminación.

Autor: Físico Computacional Experto (Rol Simulado)
Fecha: 2023-10-29 (Revisado con inicialización NpT y correcciones)
"""

import numpy as np
import matplotlib.pyplot as plt
import random
import math
import time
from tqdm import tqdm # Barra de progreso
from scipy.spatial.distance import pdist, squareform # Para g(r)
from mpl_toolkits.mplot3d import Axes3D # Para gráfico 3D
import seaborn as sns # Para estilo

# --- Parámetros Físicos y de Simulación ---
# Sistema
N_TARGET = 64              # Número de partículas OBJETIVO (<N> deseado)
DIAMETRO_ESFERA = 1.0      # Diámetro sigma (unidad de longitud)
RADIO_ESFERA = DIAMETRO_ESFERA / 2.0
VOL_ESFERA = (4./3.) * np.pi * RADIO_ESFERA**3
DIM = 3                    # Dimensiones

# Fracción de empaquetamiento objetivo
FRACCION_EMPAQ_TARGET = 0.40 # Ajustar este valor
if FRACCION_EMPAQ_TARGET <= 0 or FRACCION_EMPAQ_TARGET >= (np.pi / (3*np.sqrt(2))):
    raise ValueError(f"Fracción de empaquetamiento objetivo ({FRACCION_EMPAQ_TARGET:.3f}) fuera de rango físico (0, ~0.74)")

# Calcular V y L basado en N_TARGET y eta_target
rho_target = FRACCION_EMPAQ_TARGET / VOL_ESFERA if VOL_ESFERA > 0 else 0
if rho_target <= 0: raise ValueError("Densidad objetivo debe ser positiva")
V = N_TARGET / rho_target
L = V**(1.0/DIM)

# Condiciones Termodinámicas
T = 1.0                    # Temperatura (en unidades de kb=1)
kb = 1.0                   # Constante de Boltzmann
beta = 1.0 / (kb * T)      # beta = 1/T

# --- Estimación de la Actividad Z usando Carnahan-Starling ---
def calcular_actividad_cs(n_target, eta_target):
    """Estima el parámetro de actividad Z = N_target * exp(beta*mu_ex) usando CS (3D)."""
    if DIM != 3:
         print("Advertencia: Estimación CS de Z solo implementada para 3D. Usando Z=N_target.")
         return float(n_target)
    if eta_target <= 0 or eta_target >= 1.0:
        print(f"Advertencia: eta_target ({eta_target:.3f}) inválido para CS. Usando Z=N_target.")
        return float(n_target)

    numerator = eta_target * (8.0 - 9.0 * eta_target + 3.0 * eta_target**2)
    denominator = (1.0 - eta_target)**3
    if abs(denominator) < 1e-12: # Evitar división por cero
        beta_mu_ex = np.inf
    else:
        beta_mu_ex = numerator / denominator

    try:
        # Usamos np.exp para manejar potencialmente infinito
        activity = n_target * np.exp(beta_mu_ex)
        # Limitar actividad si es demasiado grande (puede indicar inestabilidad cerca de eta=1)
        activity = min(activity, n_target * 1e9)
    except OverflowError:
        activity = n_target * 1e9

    # Asegurar que la actividad no sea cero o negativa
    activity = max(activity, 1e-9)

    return activity

activity_param = calcular_actividad_cs(N_TARGET, FRACCION_EMPAQ_TARGET)

# --- Parámetros de Simulación ---
n_steps = 500000   # Aumentar pasos para GCMC
eq_fraction = 0.4  # Aumentar equilibrio para GCMC
move_probability = 0.8 # Probabilidad de intentar mover
delta_max_move = 0.05 * DIAMETRO_ESFERA # Ajustar para aceptación de ~50%

# Parámetros para g(r)
calc_g_r = True
dr_g_r = 0.02 * DIAMETRO_ESFERA
r_max_g_r = L / 2.0 # Basado en L calculado
n_bins_g_r = int(r_max_g_r / dr_g_r) if L > 0 and dr_g_r > 0 else 0
if n_bins_g_r <= 0: calc_g_r = False

# Semilla aleatoria
SEMILLA_ALEATORIA = 42
random.seed(SEMILLA_ALEATORIA)
np.random.seed(SEMILLA_ALEATORIA)

# --- Estructura de Datos del Sistema ---
# Lista de arrays numpy [x, y, z]. Variable global.
positions = []

# --- Funciones Auxiliares y de PBC ---
def distancia_min_imagen_pbc(dr, box_L):
    """Aplica la convención de imagen mínima para un vector de diferencias dr."""
    return dr - box_L * np.rint(dr / box_L)

def verificar_solapamiento_unica(pos_nueva, indice_ignorar, current_positions_list, box_L, diametro_sq):
    """Verifica si 'pos_nueva' solapa con alguna otra partícula existente (usa lista)."""
    N_current = len(current_positions_list)
    if N_current == 0: return False
    # Si estamos moviendo la única partícula, no hay otras para comprobar
    if N_current == 1 and indice_ignorar == 0: return False

    for j, pos_j in enumerate(current_positions_list):
        if indice_ignorar is not None and indice_ignorar == j:
            continue
        dr = distancia_min_imagen_pbc(pos_nueva - pos_j, box_L)
        distancia_sq = np.sum(dr**2)
        if distancia_sq < diametro_sq:
            return True # Hay solapamiento
    return False # No hay solapamiento

def verificar_solapamiento_total(current_positions_array, box_L, diametro_sq):
    """Verifica si hay ALGUN solapamiento en la configuración dada (usa array numpy)."""
    N_current = current_positions_array.shape[0]
    if N_current <= 1: return False
    try:
        dist_sq_vector = pdist(current_positions_array,
                               lambda u, v: np.sum(distancia_min_imagen_pbc(u-v, box_L)**2))
        return np.any(dist_sq_vector < diametro_sq)
    except ValueError: # Puede ocurrir si solo hay 1 partícula después de filtrar
        return False
    except Exception as e:
        print(f"Error en pdist (verificar_solapamiento_total): {e}")
        return True # Asumir solapamiento en caso de error


# --- Función de Inicialización (Adaptada de NpT) ---
def inicializar_configuracion_hs(N_init, L_init, diametro):
    """Inicializa posiciones sin solapamiento. Devuelve lista de posiciones."""
    print(f"Inicializando {N_init} esferas en caja inicial L={L_init:.3e}...")
    diametro_sq = diametro**2
    initial_positions = [] # Usar lista local

    vol_esfera_init = (4./3.) * np.pi * (diametro/2.0)**3 if DIM == 3 else np.pi * (diametro/2.0)**2
    eta_init_calc = N_init * vol_esfera_init / L_init**DIM if L_init > 0 else 0

    if DIM == 3 and N_init >= 4 and eta_init_calc > 0.01:
        print(f"Inicializando en red FCC (eta_init={eta_init_calc:.3f})...")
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
         print("Inicializando aleatoriamente...")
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
              raise RuntimeError(f"No se pudo inicializar aleatoriamente sin solapamiento tras {intentos_total} intentos. Eta={eta_init_calc:.3f}.")
         initial_positions = pos_temp_list

    # Verificar solapamientos finales
    if verificar_solapamiento_total(np.array(initial_positions), L_init, diametro_sq):
         print(f"ADVERTENCIA: ¡Configuración inicial L={L_init:.3e} tiene solapamientos después de inicializar!")
    else:
         print(f"Configuración inicial generada con N={len(initial_positions)}.")

    return initial_positions


# --- Funciones GCMC (Usan/Modifican la lista global 'positions') ---
def add_particle_gcmc(box_L):
    """Genera posición e intenta añadir partícula si no hay solapamiento."""
    global positions
    diametro_sq = DIAMETRO_ESFERA**2
    intentos_max = 100
    for _ in range(intentos_max):
        pos_intento = np.random.uniform(0.0, box_L, size=DIM)
        if not verificar_solapamiento_unica(pos_intento, None, positions, box_L, diametro_sq):
            positions.append(pos_intento)
            return True
    return False

def remove_particle_gcmc(index):
    """Elimina la partícula en el índice especificado."""
    global positions
    N_current = len(positions)
    if N_current == 0 or index < 0 or index >= N_current: return
    last_idx = N_current - 1
    if index != last_idx:
        positions[index] = positions[last_idx]
    positions.pop()

def mover_particula_gcmc(delta_max):
    """Intenta mover una partícula aleatoria."""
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
    """Intenta la creación de una partícula para esferas duras."""
    prob_acc_thermo = activity_param / (N + 1.0) if N >= 0 else 0
    acceptance_ratio_thermo = min(1.0, prob_acc_thermo)
    if random.random() < acceptance_ratio_thermo:
        if add_particle_gcmc(box_L): return True
        else: return False
    else: return False

def trial_destroy_hs(N, activity_param):
    """Intenta la destrucción de una partícula aleatoria."""
    if N <= 0: return False
    # Asegurar que activity_param no cause división por cero si es muy pequeño/cero
    if activity_param < 1e-20: return True # Si Z es casi 0, siempre destruir

    prob_acc_thermo = N / activity_param
    acceptance_ratio_thermo = min(1.0, prob_acc_thermo)
    if random.random() < acceptance_ratio_thermo:
        idx_to_remove = random.randint(0, N - 1)
        remove_particle_gcmc(idx_to_remove)
        return True
    else: return False

# --- Función g(r) (Sin cambios) ---
def calcular_g_r_hs(posiciones_list, L_actual, N_actual, diametro, r_max, n_bins_param):
    """Calcula g(r) para la configuración actual (adaptado para lista)."""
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
        print(f"Error calculando g(r): {e}")
        return radii, np.zeros(n_bins_param)
    return radii, g_r_hist

# --- Función Principal de Simulación GCMC ---
def run_simulation_gcmc_hs(box_L, activity_param_in, diametro,
                           n_steps, eq_fraction, move_prob, delta_move):
    """Ejecuta la simulación GCMC completa para esferas duras."""
    global positions # Usa y modifica la lista global

    print("Generando configuración inicial...")
    # Llamar a la inicialización y asignar a la variable global 'positions'
    positions = inicializar_configuracion_hs(N_TARGET, box_L, diametro)
    print(f"Configuración inicial con {len(positions)} partículas.")

    print("\nIniciando simulación muVT para Esferas Duras...")
    print(f"Volumen V = {box_L**3:.3e}, L = {box_L:.3e}")
    print(f"Temperatura T = {T:.1f}")
    print(f"Actividad Z (estimada por CS para eta={FRACCION_EMPAQ_TARGET:.3f}) = {activity_param_in:.3f}")
    print(f"Diámetro Esfera sigma = {diametro:.3e}")
    print(f"Pasos MC = {n_steps}")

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

    for step in tqdm(range(n_steps), desc="Pasos GCMC HS"):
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
    print(f"Simulación completada en {tiempo_total:.2f} segundos.")

    N_history_np = np.array(N_history)
    N_avg = np.mean(N_history_np) if N_history else 0
    N_std = np.std(N_history_np) if N_history else 0
    eta_avg = N_avg * VOL_ESFERA / V if V > 0 else 0
    rho_avg = N_avg / V if V > 0 else 0

    acc_rate_create = (n_create_accepted / n_create_attempts * 100) if n_create_attempts > 0 else 0
    acc_rate_destroy = (n_destroy_accepted / n_destroy_attempts * 100) if n_destroy_attempts > 0 else 0
    acc_rate_move = (n_move_accepted / n_move_attempts * 100) if n_move_attempts > 0 else 0

    g_r_avg = g_r_sum / n_g_r_samples if calc_g_r and g_r_sum is not None and n_g_r_samples > 0 else np.zeros(n_bins_g_r if n_bins_g_r>0 else 1)


    print("\n--- Resultados de la Simulación GCMC (Esferas Duras) ---")
    print(f"N Partículas Objetivo = {N_TARGET}")
    print(f"Fracc. Empaq. Objetivo eta_target = {FRACCION_EMPAQ_TARGET:.4f}")
    print(f"Actividad Z usada (estimada por CS) = {activity_param_in:.3f}")
    print("------------------------------------------------------")
    print(f"Número promedio <N>_sim = {N_avg:.3f}")
    print(f"Densidad promedio rho_sim = {rho_avg:.3e}")
    print(f"Fracción Empaq. promedio eta_sim = {eta_avg:.4f}")
    print(f"Desviación estándar N, sigma_N = {N_std:.3f}")
    print(f"Tasa aceptación creación: {acc_rate_create:.2f}%")
    print(f"Tasa aceptación destrucción: {acc_rate_destroy:.2f}%")
    print(f"Tasa aceptación movimiento: {acc_rate_move:.2f}%")

    final_positions = np.array(positions)
    return N_history_np, N_avg, N_std, final_positions, radii_g_r_fixed, g_r_avg


# --- Funciones de Visualización (Idénticas a la versión GCMC anterior) ---
def plot_results_gcmc_hs(N_history, N_avg, N_std, activity_param_plot,
                         positions_plot, box_L, radii, g_r, diametro_plot):
    """Genera gráficos de los resultados GCMC."""
    print("Generando gráficos...")
    sns.set_theme(style="darkgrid")

    # Figura 1: Evolución Temporal de N
    fig1, ax1 = plt.subplots(figsize=(10, 5))
    if N_history.size > 0:
        steps_prod = np.arange(len(N_history))
        ax1.plot(steps_prod, N_history, '-', lw=0.5, alpha=0.7, label='N(paso)')
    ax1.axhline(N_avg, color='r', linestyle='-', lw=2, label=f'<N>_sim = {N_avg:.2f}')
    ax1.axhline(activity_param_plot, color='purple', linestyle=':', lw=2, label=f'Actividad Z = {activity_param_plot:.2f}')
    ax1.axhline(N_TARGET, color='orange', linestyle='--', lw=2, label=f'N Target = {N_TARGET}')
    ax1.set_xlabel('Paso de Monte Carlo (Producción)')
    ax1.set_ylabel('Número de Partículas (N)')
    ax1.set_title('Evolución del Número de Partículas (GCMC Esferas Duras)')
    ax1.legend()
    ax1.grid(True)
    plt.tight_layout()
    plt.savefig('gcmc_hs_N_vs_step_CS.png', dpi=300)

    # Figura 2: Histograma de N
    fig2, ax2 = plt.subplots(figsize=(8, 6))
    if N_history.size > 0:
        min_N, max_N = int(np.min(N_history)), int(np.max(N_history))
        bins = np.arange(min_N, max_N + 2) - 0.5
        sns.histplot(N_history, bins=bins, stat='probability', kde=False, ax=ax2,
                     alpha=0.7, label='Distribución N (Sim.)')
    ax2.axvline(N_avg, color='r', linestyle='-', lw=2, label=f'<N>_sim = {N_avg:.2f}')
    ax2.set_xlabel('Número de Partículas (N)')
    ax2.set_ylabel('Probabilidad P(N)')
    ax2.set_title('Histograma del Número de Partículas')
    ax2.legend()
    ax2.grid(True)
    plt.tight_layout()
    plt.savefig('gcmc_hs_N_histogram_CS.png', dpi=300)

    # Figura 3: Función g(r) (si se calculó)
    if calc_g_r and radii is not None and g_r is not None and radii.size > 0 and np.any(g_r>0):
         fig3, ax3 = plt.subplots(figsize=(8, 6))
         rho_avg_plot = N_avg / (box_L**DIM) if box_L > 0 else 0
         vol_esfera_plot = (4./3.)*np.pi*(diametro_plot/2.0)**3 if DIM==3 else np.pi*(diametro_plot/2.0)**2
         eta_avg_plot = rho_avg_plot * vol_esfera_plot
         ax3.plot(radii / diametro_plot, g_r, '.-', markersize=6, linewidth=1.5, label='g(r) Simulación GCMC')
         ax3.axhline(1.0, color='grey', linestyle='--', label='Gas Ideal (g(r)=1)')
         ax3.axvline(1.0, color='black', linestyle=':', label='Contacto (r=$\sigma$)')
         ax3.set_xlabel('Distancia Normalizada ($r / \sigma$)')
         ax3.set_ylabel('Función de Distribución Radial $g(r)$')
         ax3.set_title(f'g(r) Esferas Duras GCMC (<N>={N_avg:.1f}, <$\\eta$>={eta_avg_plot:.3f})')
         ax3.set_xlim(0, r_max_g_r / diametro_plot if diametro_plot > 0 else r_max_g_r)
         ax3.set_ylim(bottom=-0.1)
         ax3.legend()
         ax3.grid(True)
         plt.tight_layout()
         plt.savefig('gcmc_hs_g_r_CS.png', dpi=300)
    elif calc_g_r:
         print("Advertencia: No se generaron datos válidos de g(r) para graficar.")

    # Figura 4: Configuración Final 3D (Opcional)
    if positions_plot.shape[0] > 0 and DIM == 3:
        fig4 = plt.figure(figsize=(8, 8))
        ax4 = fig4.add_subplot(111, projection='3d')
        pos_array_final = np.array(positions_plot) # Asegurar que es numpy array
        ax4.scatter(pos_array_final[:, 0], pos_array_final[:, 1], pos_array_final[:, 2], s=20, alpha=0.7)
        ax4.set_xlim(0, box_L); ax4.set_ylim(0, box_L); ax4.set_zlim(0, box_L)
        ax4.set_xlabel('X'); ax4.set_ylabel('Y'); ax4.set_zlabel('Z')
        ax4.set_title(f'Configuración Final GCMC HS (N={positions_plot.shape[0]})')
        plt.tight_layout()
        plt.savefig('gcmc_hs_final_config_CS.png', dpi=300)

    print("Gráficos generados y guardados como .png")
    plt.show()

# --- Ejecución Principal ---
if __name__ == "__main__":
    # Ejecutar la simulación usando la actividad estimada por CS
    N_hist, N_prom, N_stdev, pos_fin, radii_fin, g_r_fin = run_simulation_gcmc_hs(
        L, activity_param, DIAMETRO_ESFERA, n_steps, eq_fraction,
        move_probability, delta_max_move
    )

    # Graficar los resultados si hay datos de producción
    if N_hist.size > 0:
        plot_results_gcmc_hs(N_hist, N_prom, N_stdev, activity_param,
                           pos_fin, L, radii_fin, g_r_fin, DIAMETRO_ESFERA)
    else:
        print("No se generaron datos de producción para graficar.")