#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Mar 30 20:11:19 2025

@author: aalbesa
"""

#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Simulación de un Gas de Esferas Duras 2D/3D en el Ensamble Canónico (NVT)
mediante Monte Carlo.

Este script simula N partículas esféricas duras (diámetro sigma) en una caja
cúbica (o cuadrada) de volumen V a temperatura T constante (aunque T no afecta
la dinámica directamente, es parte del ensamble). Se utiliza Monte Carlo
para muestrear configuraciones permitidas (sin solapamiento) moviendo
partículas y se calculan propiedades estructurales como la función de
distribución radial g(r).

Autor: Físico Computacional Experto (Rol Simulado)
Fecha: 2023-10-29
"""

import numpy as np
import matplotlib.pyplot as plt
import time
from tqdm import tqdm # Barra de progreso
import seaborn as sns # Para estilo
from scipy.spatial.distance import pdist, squareform # Para calcular distancias eficientemente
import random

# --- Parámetros del Sistema y Simulación ---
# Sistema
N = 64                     # Número de partículas
DIM = 3                    # Dimensiones (2 o 3)
DIAMETRO_ESFERA = 1.0      # Diámetro sigma de las esferas duras
RADIO_ESFERA = DIAMETRO_ESFERA / 2.0
VOL_ESFERA = (4./3.) * np.pi * RADIO_ESFERA**3 if DIM == 3 else np.pi * RADIO_ESFERA**2

# Densidad y Caja
# Definir por densidad numérica rho = N/V o por fracción de empaquetamiento eta = rho * vol_esfera
FRACCION_EMPAQ = 0.35      # Fracción de volumen ocupado (eta). Típico para gas/líquido diluido.
# FRACCION_EMPAQ = 0.45    # Cerca de la congelación en 3D
rho = FRACCION_EMPAQ / VOL_ESFERA # Densidad numérica
V = N / rho                # Volumen total de la caja
L = V**(1.0/DIM)           # Lado de la caja (cúbica o cuadrada)

# Temperatura (no afecta dinámica pero sí beta para presión virial si se calculara)
T = 1.0
kb = 1.0
beta = 1.0 / (kb * T)

# Parámetros de Monte Carlo
n_steps = 10000   # Número total de pasos MC (intentos de mover una partícula)
eq_fraction = 0.2  # Fracción de pasos para equilibrio
delta_max = 0.05 * DIAMETRO_ESFERA # Amplitud máxima del desplazamiento (ajustar para ~30-50% aceptación)

# Parámetros para g(r)
dr_g_r = 0.02 * DIAMETRO_ESFERA # Ancho del bin para g(r)
r_max_g_r = L / 2.0             # Distancia máxima para calcular g(r) (mitad de la caja por PBC)
n_bins_g_r = int(r_max_g_r / dr_g_r)

# Semilla aleatoria para reproducibilidad
SEMILLA_ALEATORIA = 42
random.seed(SEMILLA_ALEATORIA)
np.random.seed(SEMILLA_ALEATORIA)

# --- Funciones de la Simulación ---

def inicializar_configuracion(N, L, diametro):
    """
    Inicializa posiciones de N esferas duras sin solapamiento.
    Intenta colocar en red y luego perturbar, o aleatorio con verificación.
    Aquí usamos aleatorio con verificación (puede ser lento a alta densidad).
    """
    print(f"Inicializando {N} esferas en caja de lado L={L:.3f}...")
    posiciones = np.zeros((N, DIM))
    n_colocadas = 0
    intentos_max_por_particula = N * 100 # Límite para evitar bucle infinito

    while n_colocadas < N:
        pos_intento = np.random.uniform(0.0, L, size=DIM)
        solapamiento = False
        intentos = 0
        while not solapamiento and intentos < intentos_max_por_particula:
             pos_intento = np.random.uniform(0.0, L, size=DIM)
             # Verificar solapamiento con las ya colocadas
             if n_colocadas > 0:
                 distancias_sq = np.sum(distancia_min_imagen_pbc(pos_intento - posiciones[:n_colocadas], L)**2, axis=1)
                 if np.any(distancias_sq < diametro**2):
                     solapamiento = True # Hay solapamiento
                 else:
                     solapamiento = False # No hay solapamiento
             else: # Primera partícula
                 solapamiento = False

             if solapamiento:
                 intentos += 1
             else:
                 # Posición válida encontrada
                 posiciones[n_colocadas] = pos_intento
                 n_colocadas += 1
                 break # Salir del while de intentos
        if intentos == intentos_max_por_particula and solapamiento:
             raise RuntimeError(f"No se pudo colocar la partícula {n_colocadas+1} sin solapamiento después de {intentos} intentos. Densidad demasiado alta o mala suerte?")


    print(f"Configuración inicial generada con {N} partículas.")
    return posiciones

def distancia_min_imagen_pbc(dr, L):
    """Aplica la convención de imagen mínima para un vector de diferencias dr en una caja L con PBC."""
    # Asegura que cada componente de dr esté en [-L/2, L/2)
    return dr - L * np.rint(dr / L)

def verificar_solapamiento_particula(idx, pos_nueva, posiciones, L, diametro):
    """Verifica si la partícula 'idx' en 'pos_nueva' solapa con alguna otra."""
    N = len(posiciones)
    for j in range(N):
        if idx == j: continue # No verificar consigo misma
        # Calcular diferencia vectorial con imagen mínima
        dr = distancia_min_imagen_pbc(pos_nueva - posiciones[j], L)
        distancia_sq = np.sum(dr**2)
        if distancia_sq < diametro**2:
            return True # Hay solapamiento
    return False # No hay solapamiento

def mover_particula_hs(posiciones, L, diametro, delta_max):
    """
    Intenta mover una partícula aleatoria.
    Acepta solo si la nueva posición no causa solapamiento.
    Devuelve True si el movimiento fue aceptado, False si no.
    """
    N = len(posiciones)
    if N == 0: return False

    # 1. Elegir partícula
    idx = np.random.randint(0, N)
    pos_actual = posiciones[idx].copy()

    # 2. Proponer desplazamiento y nueva posición con PBC
    desplazamiento = np.random.uniform(-delta_max, delta_max, size=DIM)
    pos_nueva_temporal = pos_actual + desplazamiento
    pos_nueva = pos_nueva_temporal % L # Aplicar PBC

    # 3. Verificar solapamiento en la nueva posición
    if not verificar_solapamiento_particula(idx, pos_nueva, posiciones, L, diametro):
        # 4. Aceptar movimiento
        posiciones[idx] = pos_nueva
        return True
    else:
        # 5. Rechazar movimiento
        return False

# --- Funciones de Cálculo de Observables ---

def calcular_g_r(posiciones, L, N, diametro, r_max, n_bins):
    """Calcula la función de distribución radial g(r)."""
    if N < 2: return np.zeros(n_bins), np.zeros(n_bins)

    rho_global = N / (L**DIM)
    dr = r_max / n_bins
    radii = np.linspace(dr/2.0, r_max - dr/2.0, n_bins) # Centros de los bins
    g_r_hist = np.zeros(n_bins)

    # Calcular todas las distancias entre pares usando imagen mínima
    dist_sq_matrix = squareform(pdist(posiciones, metric=lambda u, v: np.sum(distancia_min_imagen_pbc(u-v, L)**2)))
    # Llenar la diagonal con infinito para evitar contar distancia cero
    np.fill_diagonal(dist_sq_matrix, np.inf)
    # Tomar la raíz cuadrada para obtener distancias reales
    dist_matrix = np.sqrt(dist_sq_matrix)

    # Crear histograma de distancias
    hist, bin_edges = np.histogram(dist_matrix[dist_matrix < r_max], bins=n_bins, range=(0, r_max))

    # Normalizar para obtener g(r)
    for i in range(n_bins):
        r_lower = bin_edges[i]
        r_upper = bin_edges[i+1]
        # Volumen de la capa esférica (o anular en 2D)
        if DIM == 3:
            vol_capa = (4.0/3.0) * np.pi * (r_upper**3 - r_lower**3)
        elif DIM == 2:
            vol_capa = np.pi * (r_upper**2 - r_lower**2)
        else: # DIM == 1
             vol_capa = 2.0 * dr # Dos segmentos de longitud dr

        # Número ideal de partículas en la capa = densidad * volumen
        n_ideal = rho_global * vol_capa
        # g(r) = (Número real / Número ideal) / N --> Correcto: (Número real / N) / (Número ideal / N)
        # g(r) = (Número promedio de partículas en la capa alrededor de una partícula dada) / (Densidad * Volumen de la capa)
        # El histograma cuenta N*(N-1)/2 pares. Dividimos por N/2 para obtener el número promedio alrededor de una partícula.
        # O más fácil: hist[i] tiene cuentas de pares. Dividir por N y por n_ideal.
        if n_ideal > 1e-9: # Evitar división por cero
             g_r_hist[i] = hist[i] / (N * n_ideal) # Normalización correcta


    return radii, g_r_hist


def calcular_presion_cs(rho, diametro, beta=1.0):
     """Calcula la presión usando la ecuación de Carnahan-Starling (aproximada, mejor para 3D)."""
     if DIM != 3: return np.nan # CS es para 3D
     eta = rho * (np.pi / 6.0) * diametro**3 # Fracción de empaquetamiento
     if eta >= 1.0: return np.inf # Densidad no física
     Z = (1 + eta + eta**2 - eta**3) / (1 - eta)**3 # Factor de compresibilidad
     P = rho * (1.0 / beta) * Z # P = rho * kb * T * Z
     return P

def calcular_presion_virial2(rho, diametro, beta=1.0):
    """Calcula la presión aproximada por expansión en virial hasta B2."""
    vol_esfera_unit = (4./3.)*np.pi*(0.5)**3 if DIM==3 else np.pi*(0.5)**2
    B2_factor = 2**(DIM-1) * DIM * vol_esfera_unit # B2 = 2^(d-1)*d*v0 para d-esferas unitarias
    B2 = B2_factor * diametro**DIM # Escalar con el diámetro real

    P_ideal = rho / beta # rho * kb * T
    P = P_ideal * (1 + B2 * rho)
    return P


# --- Función Principal de Simulación ---

def run_simulation_nvt_hs(N, L, diametro, n_steps, eq_fraction, delta_max):
    """Ejecuta la simulación Monte Carlo NVT completa para esferas duras."""

    posiciones = inicializar_configuracion(N, L, diametro)

    print(f"Iniciando simulación NVT para Esferas Duras...")
    print(f"N={N}, L={L:.3f}, V={L**DIM:.3f}, rho={N/L**DIM:.4f}")
    print(f"Fracción Empaq. eta = {rho * VOL_ESFERA:.4f}")
    print(f"Pasos MC={n_steps}, delta_max={delta_max:.4f}")

    n_eq_steps = int(n_steps * eq_fraction)
    n_prod_steps = n_steps - n_eq_steps

    n_move_attempts = 0
    n_move_accepted = 0
    g_r_sum = np.zeros(n_bins_g_r)
    n_g_r_samples = 0

    start_time = time.time()

    # Bucle principal de MC
    for step in tqdm(range(n_steps), desc="Pasos NVT HS"):
        # Intento de Mover Partícula
        n_move_attempts += 1
        aceptado = mover_particula_hs(posiciones, L, diametro, delta_max)
        if aceptado:
            n_move_accepted += 1

        # Medir g(r) durante la producción (cada cierto número de pasos)
        if step >= n_eq_steps and step % (n_steps // 1000 + 1) == 0: # Muestrear ~1000 veces
             radii, g_r_current = calcular_g_r(posiciones, L, N, diametro, r_max_g_r, n_bins_g_r)
             g_r_sum += g_r_current
             n_g_r_samples += 1

    end_time = time.time()
    tiempo_total = end_time - start_time

    print(f"Simulación completada en {tiempo_total:.2f} segundos.")

    # Calcular promedios
    g_r_avg = g_r_sum / n_g_r_samples if n_g_r_samples > 0 else np.zeros(n_bins_g_r)
    acc_rate_move = (n_move_accepted / n_move_attempts * 100
                     if n_move_attempts > 0 else 0)

    # Calcular presión estimada
    P_CS = calcular_presion_cs(rho, diametro, beta) if DIM==3 else np.nan
    P_B2 = calcular_presion_virial2(rho, diametro, beta)

    print("\n--- Resultados de la Simulación ---")
    print(f"Tasa aceptación mov. partícula: {acc_rate_move:.2f}%")
    print(f"Presión estimada (Virial B2) P*beta/rho = {(P_B2*beta/rho):.4f}" if not np.isnan(P_B2) else "N/A")
    if DIM == 3:
        print(f"Presión estimada (Carnahan-Starling) P*beta/rho = {(P_CS*beta/rho):.4f}" if not np.isnan(P_CS) else "N/A")


    return radii, g_r_avg, posiciones # Devolver resultados para graficar

# --- Funciones de Visualización ---

def graficar_resultados_hs(radii, g_r, posiciones, L, N, diametro, P_B2, P_CS):
    """Genera gráficos para visualizar g(r) y configuración."""
    print("Generando gráficos...")
    sns.set_theme(style="darkgrid")

    # Figura 1: Función de Distribución Radial g(r)
    fig1, ax1 = plt.subplots(figsize=(8, 6))
    ax1.plot(radii / diametro, g_r, 'o-', markersize=4, linewidth=1.5, label='g(r) Simulación MC')
    ax1.axhline(1.0, color='grey', linestyle='--', label='Gas Ideal (g(r)=1)')
    ax1.axvline(1.0, color='black', linestyle=':', label='Contacto (r=$\sigma$)')
    ax1.set_xlabel('Distancia Normalizada ($r / \sigma$)')
    ax1.set_ylabel('Función de Distribución Radial $g(r)$')
    ax1.set_title(f'g(r) para Esferas Duras (N={N}, $\eta$={FRACCION_EMPAQ:.3f})')
    ax1.set_xlim(0, r_max_g_r / diametro)
    ax1.set_ylim(bottom=0)
    ax1.legend()
    ax1.grid(True)
    plt.tight_layout()
    plt.savefig('hs_nvt_g_r.png', dpi=300)

    # Figura 2: Configuración Final (2D o 3D)
    if DIM == 2:
        fig2, ax2 = plt.subplots(figsize=(8, 8))
        ax2.set_title(f'Configuración Final Esferas Duras 2D (N={N})')
        # Dibujar círculos en lugar de puntos
        for i in range(N):
            circle = plt.Circle((posiciones[i, 0], posiciones[i, 1]),
                                radius=RADIO_ESFERA, edgecolor='b', facecolor='lightblue', alpha=0.7)
            ax2.add_patch(circle)
            # Para PBC, dibujar imágenes si están cerca del borde (más complejo)
        ax2.set_xlim(0, L)
        ax2.set_ylim(0, L)
        ax2.set_xlabel('X')
        ax2.set_ylabel('Y')
        ax2.set_aspect('equal', adjustable='box')
        ax2.grid(True)
        plt.tight_layout()
        plt.savefig('hs_nvt_config_2d.png', dpi=300)

    elif DIM == 3:
        fig2 = plt.figure(figsize=(8, 8))
        ax2 = fig2.add_subplot(111, projection='3d')
        ax2.scatter(posiciones[:, 0], posiciones[:, 1], posiciones[:, 2], s=20, alpha=0.7)
        ax2.set_xlim(0, L); ax2.set_ylim(0, L); ax2.set_zlim(0, L)
        ax2.set_xlabel('X'); ax2.set_ylabel('Y'); ax2.set_zlabel('Z')
        ax2.set_title(f'Configuración Final Esferas Duras 3D (N={N})')
        plt.tight_layout()
        plt.savefig('hs_nvt_config_3d.png', dpi=300)

    print("Gráficos generados y guardados como .png")
    plt.show()


# --- Ejecución Principal ---
if __name__ == "__main__":
    # Ejecutar la simulación
    radios_g_r, g_r_promedio, pos_finales = run_simulation_nvt_hs(
        N, L, DIAMETRO_ESFERA, n_steps, eq_fraction, delta_max
    )

    # Calcular presiones teóricas finales
    rho_final = N / (L**DIM)
    P_B2_final = calcular_presion_virial2(rho_final, DIAMETRO_ESFERA, beta)
    P_CS_final = calcular_presion_cs(rho_final, DIAMETRO_ESFERA, beta) if DIM==3 else np.nan


    # Graficar los resultados si hay datos
    if radios_g_r.size > 0 and g_r_promedio.size > 0:
        graficar_resultados_hs(radios_g_r, g_r_promedio, pos_finales, L, N, DIAMETRO_ESFERA, P_B2_final, P_CS_final)
    else:
        print("No se generaron suficientes datos de g(r) para graficar.")