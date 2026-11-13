#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Mar 30 21:01:08 2025

@author: aalbesa
"""

#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Simulación de un Gas de Esferas Duras 3D en el Ensamble Isotermo-Isobárico (NpT)
mediante Monte Carlo. (Versión revisada y completa)

Este script simula N partículas esféricas duras (diámetro sigma) en una caja
cúbica cuyo volumen V fluctúa para mantener la presión P constante,
a temperatura T fija. Se utilizan movimientos de partículas y cambios de volumen
con el criterio de aceptación de Metropolis adaptado para NpT. Se calcula
el volumen promedio, la densidad y la función de distribución radial g(r).

Autor: Físico Computacional Experto (Rol Simulado)
Fecha: 2023-10-29 (Revisado)
"""

import numpy as np
import matplotlib.pyplot as plt
import random
import math
import time
from tqdm import tqdm # Barra de progreso
import seaborn as sns # Para estilo
from scipy.spatial.distance import pdist, squareform # Para g(r)
from mpl_toolkits.mplot3d import Axes3D # Para gráfico 3D

# --- Parámetros Físicos y de Simulación ---
# Sistema
N = 100                     # Número de partículas (fijo)
DIAMETRO_ESFERA = 1.0      # Diámetro sigma de las esferas duras (unidad de longitud)
RADIO_ESFERA = DIAMETRO_ESFERA / 2.0
VOL_ESFERA = (4./3.) * np.pi * RADIO_ESFERA**3
DIM = 3                    # Dimensiones

# Condiciones Termodinámicas
T = 1.0                    # Temperatura (en unidades de kb=1)
kb = 1.0                   # Constante de Boltzmann
beta = 1.0 / (kb * T)      # beta = 1/T
P =90.0                    # Presión externa (en unidades de kb*T / sigma^3)
                           # Ajustar P para obtener la densidad deseada

# Valor teórico del volumen esperado para gas ideal (solo referencia)
V_ideal_ref = (N * kb * T) / P if P > 0 else np.inf
L_ideal_ref = V_ideal_ref**(1.0/DIM) if P > 0 else np.inf

# Parámetros de Monte Carlo
n_steps = 5000   # Número total de CICLOS MC
                   # Un ciclo = N intentos de mover partícula + 1 intento de cambiar V
eq_fraction = 0.1  # Fracción de pasos para equilibrio

# Amplitudes máximas para los movimientos de prueba
# Ajustar para obtener tasas de aceptación razonables (~30-50%)
delta_pos_max = 0.05 * DIAMETRO_ESFERA # Amplitud máx. desplazamiento partícula
delta_lnV_max = 0.02                   # Amplitud máx. para cambio en ln(V)

# Volumen inicial (puede ser una estimación o diferente)
# Empezar desde una densidad moderada, ej. eta=0.2
eta_inicial = 0.2
if eta_inicial > 0:
    V_inicial = N * VOL_ESFERA / eta_inicial
else: # Si eta=0 o negativo, empezar con V grande
    V_inicial = L_ideal_ref**DIM * 2 # Empezar más grande que el ideal
L_inicial = V_inicial**(1.0/DIM)

# Parámetros para g(r)
calc_g_r = True
dr_g_r = 0.02 * DIAMETRO_ESFERA
n_bins_g_r = 150 # Suficientes bins para ver estructura
# Usar r_max basado en L inicial, podría ajustarse pero lo dejamos fijo por simplicidad
r_max_g_r = L_inicial / 2.0
if r_max_g_r <= 0 or n_bins_g_r <=0 : calc_g_r = False # Desactivar si no es válido

# Semilla aleatoria
SEMILLA_ALEATORIA = 42
random.seed(SEMILLA_ALEATORIA)
np.random.seed(SEMILLA_ALEATORIA)

# --- Estructura de Datos del Sistema ---
# Usaremos arrays numpy para eficiencia
positions = np.zeros((N, DIM)) # Array (N, 3) para coordenadas x,y,z
# Hacer current_V y current_L globales o pasarlas/retornarlas
# Usaremos globales por simplicidad en este script didáctico
current_V = V_inicial
current_L = L_inicial

# --- Funciones Auxiliares y de PBC ---

def distancia_min_imagen_pbc(dr, box_L):
    """Aplica la convención de imagen mínima para un vector de diferencias dr."""
    # Modificado para manejar arrays numpy correctamente
    return dr - box_L * np.rint(dr / box_L)

def verificar_solapamiento_unica(pos_nueva, indice_ignorar, current_positions, box_L, diametro_sq):
    """Verifica si 'pos_nueva' solapa con alguna otra partícula existente."""
    N_current = current_positions.shape[0]
    if N_current <= 1: return False # No hay otras partículas con las que solapar

    # Crear máscara para excluir la partícula movida (si aplica)
    if indice_ignorar is not None:
        mask = np.arange(N_current) != indice_ignorar
        # Verificar si la máscara deja alguna partícula para comparar
        if not np.any(mask): return False
        other_positions = current_positions[mask]
    else: # Comprobar contra todas (ej. inserción, aunque no se usa aquí)
        other_positions = current_positions

    if other_positions.shape[0] == 0: return False # No hay otras partículas

    # Calcular distancias cuadradas con PBC
    diff_vecs = distancia_min_imagen_pbc(pos_nueva - other_positions, box_L)
    distancias_sq = np.sum(diff_vecs**2, axis=1)

    return np.any(distancias_sq < diametro_sq)

def verificar_solapamiento_total(current_positions, box_L, diametro_sq):
    """Verifica si hay ALGUN solapamiento en la configuración dada."""
    N_current = current_positions.shape[0]
    if N_current <= 1: return False

    # Calcular matriz de distancias cuadradas con PBC
    # pdist calcula N*(N-1)/2 distancias
    try:
        # Usamos una función lambda dentro de pdist para la métrica PBC
        dist_sq_vector = pdist(current_positions,
                               lambda u, v: np.sum(distancia_min_imagen_pbc(u-v, box_L)**2))
    except ValueError as e:
         print(f"Error en pdist: {e}")
         print(f"Posiciones shape: {current_positions.shape}")
         # Podría ocurrir si current_positions no es un array 2D válido
         return True # Asumir solapamiento si hay error

    # Comprobar si alguna distancia cuadrada es menor que diametro_sq
    return np.any(dist_sq_vector < diametro_sq)


# --- Funciones de la Simulación NpT ---

def inicializar_configuracion_npt(N_init, L_init, diametro):
    """Inicializa posiciones sin solapamiento."""
    global positions, current_L, current_V # Modifica globales
    print(f"Inicializando {N_init} esferas en caja inicial L={L_init:.3e}...")
    diametro_sq = diametro**2

    # Determinar fracción de empaquetamiento inicial
    vol_esfera_init = (4./3.) * np.pi * (diametro/2.0)**3 if DIM == 3 else np.pi * (diametro/2.0)**2
    eta_init_calc = N_init * vol_esfera_init / L_init**DIM

    # Usar red FCC para densidades mayores (solo implementado para 3D) si no es muy diluido
    if DIM == 3 and N_init >= 4 and eta_init_calc > 0.01:
        print(f"Inicializando en red FCC (eta_init={eta_init_calc:.3f})...")
        positions = np.zeros((N_init, DIM)) # Reset global positions
        ucell = 0.5 * np.array([[0,1,1],[1,0,1],[1,1,0],[0,0,0]]) # Base FCC + origen
        n_ucell_req = math.ceil(N_init / 4.0)
        # Calcular celdas necesarias en cada dirección
        nx = math.ceil(n_ucell_req**(1.0/3.0))
        if nx == 0: nx = 1 # Evitar nx=0 si N_init < 4
        a_ucell = L_init / nx # Tamaño de celda unitaria FCC
        count = 0
        pos_temp = np.zeros((N_init, DIM))
        for ix in range(nx):
            for iy in range(nx):
                for iz in range(nx):
                    for iatom in range(4):
                         if count < N_init:
                             pos_temp[count] = (np.array([ix,iy,iz]) + ucell[iatom]) * a_ucell
                             # Añadir pequeño ruido aleatorio para romper simetría
                             pos_temp[count] += np.random.uniform(-0.01*a_ucell, 0.01*a_ucell, size=DIM)
                             count += 1
                         else: break
                    if count >= N_init: break
                if count >= N_init: break
            if count >= N_init: break
        positions = pos_temp % L_init # Aplicar PBC
    else: # Aleatorio si 2D o muy diluido
         print("Inicializando aleatoriamente (puede ser lento/fallar a alta densidad)...")
         positions = np.zeros((N_init, DIM)) # Reset global positions
         n_colocadas = 0
         intentos_max_total = N_init * 1000 # Aumentar intentos
         intentos_total = 0
         while n_colocadas < N_init and intentos_total < intentos_max_total:
             pos_intento = np.random.uniform(0.0, L_init, size=DIM)
             # Pasar 'positions[:n_colocadas]' que es un array numpy
             if not verificar_solapamiento_unica(pos_intento, None, positions[:n_colocadas], L_init, diametro_sq):
                 positions[n_colocadas] = pos_intento
                 n_colocadas += 1
             intentos_total += 1
         if n_colocadas < N_init:
              raise RuntimeError(f"No se pudo inicializar aleatoriamente sin solapamiento tras {intentos_total} intentos. Eta={eta_init_calc:.3f}. Prueba densidad inicial más baja o más intentos.")

    current_L = L_init
    current_V = L_init**DIM
    # Verificar si la configuración inicial tiene solapamientos
    if verificar_solapamiento_total(positions, current_L, diametro_sq):
         print(f"ADVERTENCIA: ¡Configuración inicial L={current_L:.3e} tiene solapamientos!")
         # Podríamos intentar corregirlo aquí, pero es complejo. Mejor ajustar eta_inicial o método.
    else:
         print(f"Configuración inicial generada con N={N}, L={current_L:.3e}, V={current_V:.3e}")


def mover_particula_npt(delta_max):
    """Intenta mover una partícula aleatoria (paso NVT dentro de NpT)."""
    global positions, current_L, DIAMETRO_ESFERA
    if N == 0: return False

    idx = np.random.randint(0, N)
    pos_actual = positions[idx].copy() # Copiar para no modificar si se rechaza
    desplazamiento = np.random.uniform(-delta_max, delta_max, size=DIM)
    pos_nueva_temp = pos_actual + desplazamiento
    pos_nueva = pos_nueva_temp % current_L # Aplicar PBC a la nueva posición propuesta

    # Verificar solapamiento de la posición nueva con el RESTO de partículas
    if not verificar_solapamiento_unica(pos_nueva, idx, positions, current_L, DIAMETRO_ESFERA**2):
        positions[idx] = pos_nueva # Aceptar: actualizar posición en el array global
        return True
    else:
        return False # Rechazar

def cambiar_volumen_npt(P_ext, beta, delta_lnV):
    """
    Intenta cambiar el volumen de la caja y reescala posiciones.
    Evalúa criterio de aceptación NpT para esferas duras.
    Devuelve True si el cambio fue aceptado, False si no.
    """
    global positions, current_V, current_L, DIAMETRO_ESFERA
    if N == 0: return False

    V_old = current_V
    L_old = current_L

    # 1. Proponer un cambio de volumen vía ln(V)
    #    Generar un factor aleatorio exp(uniform(-delta_lnV, +delta_lnV))
    log_ratio = np.random.uniform(-delta_lnV, delta_lnV)
    V_new = V_old * math.exp(log_ratio)
    if V_new <= 0: return False # Volumen no físico

    L_new = V_new**(1.0/DIM)

    # 2. Calcular factor de reescalado y posiciones de prueba
    scaling_factor = L_new / L_old
    positions_new_trial = positions * scaling_factor
    # Aplicar PBC a las posiciones de prueba (importante si L se encoge mucho)
    positions_new_trial = positions_new_trial % L_new

    # 3. Verificar si el reescalado produce solapamiento
    if verificar_solapamiento_total(positions_new_trial, L_new, DIAMETRO_ESFERA**2):
        return False # Rechazar si el NUEVO volumen causa solapamiento

    # 4. Si no hay solapamiento, calcular criterio termodinámico
    delta_V = V_new - V_old
    # log_V_ratio = math.log(V_new / V_old) # = log_ratio

    # Exponente para aceptación Metropolis
    exponent = -beta * P_ext * delta_V + N * log_ratio
    # Corrección: El término N ln(V'/V) ya está incluido en el bias de la propuesta
    # si el cambio se hace sobre ln(V). No, la fórmula estándar es con N ln(V'/V).
    acceptance_ratio = min(1.0, math.exp(exponent))

    # 5. Aceptar o rechazar basado en la probabilidad termodinámica
    if random.random() < acceptance_ratio:
        # Aceptar: Actualizar volumen, lado de caja y posiciones
        current_V = V_new
        current_L = L_new
        positions = positions_new_trial # Actualizar posiciones globales
        return True
    else:
        # Rechazar: No hacer nada
        return False

# --- Función para calcular g(r) ---
def calcular_g_r_hs(posiciones_array, L_actual, N_actual, diametro, r_max, n_bins_param):
    """Calcula g(r) para la configuración actual."""
    # (Código idéntico al proporcionado anteriormente)
    if N_actual < 2 or n_bins_param <= 0 or L_actual <=0 :
        # Devolver valores por defecto si no se puede calcular
        radii = np.linspace(0, r_max, n_bins_param + 1)[:-1] + (r_max/n_bins_param)/2.0
        return radii, np.zeros(n_bins_param)

    rho_global = N_actual / (L_actual**DIM)
    dr = r_max / n_bins_param
    radii = np.linspace(dr/2.0, r_max - dr/2.0, n_bins_param)
    g_r_hist = np.zeros(n_bins_param)

    if not isinstance(posiciones_array, np.ndarray) or posiciones_array.ndim != 2 or posiciones_array.shape[1]!=DIM:
         print("Advertencia: 'posiciones_array' inválido en calcular_g_r_hs")
         return radii, g_r_hist
         
    if posiciones_array.shape[0] < 2:
        return radii, g_r_hist

    try:
      dist_sq_matrix = squareform(pdist(posiciones_array,
                                        metric=lambda u, v: np.sum(distancia_min_imagen_pbc(u-v, L_actual)**2)))
      np.fill_diagonal(dist_sq_matrix, np.inf)
      dist_matrix = np.sqrt(dist_sq_matrix)

      # Filtrar distancias mayores a r_max antes del histograma
      valid_distances = dist_matrix[dist_matrix < r_max]
      
      if valid_distances.size > 0:
        hist, bin_edges = np.histogram(valid_distances, bins=n_bins_param, range=(0, r_max))

        for i in range(n_bins_param):
            r_lower = bin_edges[i]
            r_upper = bin_edges[i+1]
            if DIM == 3:
                vol_capa = (4.0/3.0) * np.pi * (r_upper**3 - r_lower**3)
            elif DIM == 2:
                vol_capa = np.pi * (r_upper**2 - r_lower**2)
            else: vol_capa = 2.0 * dr

            n_ideal = rho_global * vol_capa
            if n_ideal > 1e-12: # Aumentar tolerancia
                 # Normalización: el histograma cuenta pares, necesitamos promedio por partícula
                 # g(r) = (hist[i] / (N/2)) / n_ideal ??? No.
                 # g(r) = hist[i] / (N * n_ideal * (N-1)/N * dr ??? NO
                 # Normalización correcta: hist[i] / (N * rho_global * vol_capa) <- Esto es N*n_ideal
                 # Corrección: La normalización debe ser tal que g(r) -> 1 a r grandes.
                 # Número de pares en la capa = hist[i].
                 # Número promedio por partícula = hist[i] * 2 / N (porque cada partícula contribuye) ??? No.
                 # Normalización estándar:
                 norm_factor = N * rho_global * vol_capa
                 g_r_hist[i] = hist[i] / norm_factor

    except Exception as e:
         print(f"Error calculando g(r): {e}")
         # Devolver ceros en caso de error
         return radii, np.zeros(n_bins_param)


    return radii, g_r_hist

# --- Funciones de Cálculo de Presión Teórica (Añadidas) ---
def calcular_presion_cs(rho, diametro, beta=1.0, dim=3):
     """Calcula la presión usando la ecuación de Carnahan-Starling (3D)."""
     if dim != 3: return np.nan
     vol_esfera_unit = np.pi / 6.0
     eta = rho * vol_esfera_unit * diametro**dim
     if eta < 0 or eta >= (np.pi / (3*np.sqrt(2))): # Límite de empaquetamiento aleatorio ~0.64, cristalino ~0.74
         # print(f"Advertencia CS: Eta={eta:.4f} fuera de rango físico.")
         return np.nan if eta >=1 else (rho / beta if eta >=0 else np.nan)
     Z = (1.0 + eta + eta**2 - eta**3) / (1.0 - eta)**3
     P = rho * (1.0 / beta) * Z
     return P

def calcular_presion_virial2(rho, diametro, beta=1.0, dim=3):
    """Calcula la presión aproximada por expansión en virial hasta B2."""
    if rho <= 0: return 0.0
    if dim == 3:
        # B2 = 4 * vol_esfera = 4 * (pi/6)*sigma^3 = (2/3)*pi*sigma^3
        B2 = (2.0/3.0) * np.pi * diametro**3
    elif dim == 2:
        # B2 = Area_excluida / 2 ??? No. B2 = (1/2) integral(1-exp(-beta*U))dr
        # B2 = pi * sigma^2 / 2
        B2 = (np.pi / 2.0) * diametro**2
    else: # dim == 1
        # B2 = sigma
        B2 = diametro

    P_ideal = rho / beta
    P = P_ideal * (1.0 + B2 * rho)
    return P


# --- Función Principal de Simulación NpT ---

def run_simulation_npt_hs(N_sim, T_sim, P_sim, V_init, diametro,
                          n_steps_sim, eq_fraction_sim, delta_pos, delta_lnV):
    """Ejecuta la simulación Monte Carlo NpT completa para esferas duras."""

    beta_sim = 1.0 / (kb * T_sim)
    L_init = V_init**(1.0/DIM)
    # Llamar a la inicialización que modifica las variables globales
    inicializar_configuracion_npt(N_sim, L_init, diametro)

    V_ideal_ref_local = (N_sim * kb * T_sim) / P_sim if P_sim > 0 else np.inf

    print(f"Iniciando simulación NpT para Esferas Duras...")
    print(f"N={N_sim}, T={T_sim:.1f}, P={P_sim:.3e}")
    print(f"V_inicial = {current_V:.3e}, V_ideal_ref = {V_ideal_ref_local:.3e}")
    print(f"Pasos MC = {n_steps_sim}")

    n_eq_steps = int(n_steps_sim * eq_fraction_sim)
    n_prod_steps = n_steps_sim - n_eq_steps

    # Listas para guardar historial de producción
    V_history = []
    L_history = []
    rho_history = []
    eta_history = []
    
    # Contadores
    n_move_attempts, n_move_accepted = 0, 0
    n_vol_attempts, n_vol_accepted = 0, 0

    # Para g(r) promediado
    g_r_sum = np.zeros(n_bins_g_r)
    n_g_r_samples = 0
    r_max_gr_fixed = L_init / 2.0 # Usar r_max basado en L inicial
    if r_max_gr_fixed <= 0: global calc_g_r; calc_g_r = False # Desactivar si L_init es inválido
    radii_g_r_fixed = np.linspace(dr_g_r/2.0, r_max_gr_fixed - dr_g_r/2.0, n_bins_g_r) if calc_g_r else None

    start_time = time.time()

    # Bucle principal de MC: 1 ciclo = N intentos de mover + 1 intento de cambiar V
    for step in tqdm(range(n_steps_sim), desc="Ciclos NpT HS"):
        # --- N intentos de mover partícula ---
        for _ in range(N_sim):
            n_move_attempts += 1
            if mover_particula_npt(delta_pos):
                n_move_accepted += 1

        # --- 1 intento de cambiar volumen ---
        n_vol_attempts += 1
        # Pasar parámetros necesarios a cambiar_volumen_npt
        if cambiar_volumen_npt(P_sim, beta_sim, delta_lnV):
            n_vol_accepted += 1

        # Registrar observables después del equilibrio
        if step >= n_eq_steps:
            V_history.append(current_V)
            L_history.append(current_L)
            rho_history.append(N_sim / current_V)
            eta_history.append(N_sim * VOL_ESFERA / current_V)

            # Muestrear g(r)
            if calc_g_r and step % (n_steps_sim // 1000 + 1) == 0: # Muestrear ~1000 veces
                 if N_sim >= 2:
                    # Pasar el array numpy 'positions' global
                    _, g_r_current = calcular_g_r_hs(positions, current_L, N_sim, diametro, r_max_gr_fixed, n_bins_g_r)
                    if np.all(np.isfinite(g_r_current)): # Chequear si g(r) es válido
                         g_r_sum += g_r_current
                         n_g_r_samples += 1
                    # else: print(f"Advertencia: Muestra de g(r) inválida en paso {step}")


    end_time = time.time()
    tiempo_total = end_time - start_time

    print(f"Simulación completada en {tiempo_total:.2f} segundos.")

    # Calcular estadísticas finales
    V_hist_np = np.array(V_history)
    V_avg = np.mean(V_hist_np) if V_history else current_V
    V_std = np.std(V_hist_np) if V_history else 0
    rho_avg = N_sim / V_avg if V_avg > 0 else 0
    eta_avg = rho_avg * VOL_ESFERA

    acc_rate_move = (n_move_accepted / n_move_attempts * 100) if n_move_attempts > 0 else 0
    acc_rate_vol = (n_vol_accepted / n_vol_attempts * 100) if n_vol_attempts > 0 else 0

    g_r_avg = g_r_sum / n_g_r_samples if calc_g_r and n_g_r_samples > 0 else np.zeros(n_bins_g_r)

    # Calcular Presión Teórica (CS y B2) para la densidad promedio obtenida
    P_CS_avg = calcular_presion_cs(rho_avg, diametro, beta_sim, DIM)
    P_B2_avg = calcular_presion_virial2(rho_avg, diametro, beta_sim, DIM)

    print("\n--- Resultados de la Simulación NpT (Esferas Duras) ---")
    print(f"Volumen promedio <V>_sim = {V_avg:.4e} m^3")
    print(f"Densidad promedio rho_sim = {rho_avg:.4e} m^-3")
    print(f"Fracción Empaq. promedio eta_sim = {eta_avg:.4f}")
    print(f"Volumen teórico (Gas Ideal Ref.) = {V_ideal_ref_local:.4e} m^3")
    print(f"Desviación estándar V, sigma_V = {V_std:.4e}")
    # Compresibilidad k_T = Var(V) / (kb * T * <V>)
    compresibilidad_sim = (V_std**2) / (kb * T_sim * V_avg) if (kb*T_sim*V_avg) != 0 else np.nan
    # Factor de compresibilidad Z = P/(rho*kb*T)
    Z_sim = P_sim / (rho_avg / beta_sim) if rho_avg > 0 else np.nan
    print(f"Compresibilidad estimada kappa_T = {compresibilidad_sim:.4e} Pa^-1" if not np.isnan(compresibilidad_sim) else "N/A")
    print(f"Factor Compresibilidad Z_sim = P/(rho*kT) = {Z_sim:.4f}" if not np.isnan(Z_sim) else "N/A")

    print(f"Tasa aceptación mov. partícula: {acc_rate_move:.2f}%")
    print(f"Tasa aceptación cambio volumen: {acc_rate_vol:.2f}%")
    print(f"Presión externa P = {P_sim:.3e} Pa")
    print(f"Presión teórica (Virial B2 @ rho_avg) = {P_B2_avg:.3e} Pa" if not np.isnan(P_B2_avg) else "N/A")
    print(f"Presión teórica (CS @ rho_avg, 3D) = {P_CS_avg:.3e} Pa" if not np.isnan(P_CS_avg) else "N/A")

    # Devolver resultados necesarios para graficar
    return V_hist_np, V_avg, V_std, positions, radii_g_r_fixed if calc_g_r else None, g_r_avg if calc_g_r else None


# --- Funciones de Visualización (Adaptadas para NpT) ---

def plot_results_npt_hs(V_history, V_avg, V_std, V_ideal_ref, N_plot, P_plot, T_plot,
                        positions_plot, L_final, radii, g_r, diametro_plot):
    """Genera gráficos de los resultados de NpT."""
    print("Generando gráficos...")
    sns.set_theme(style="darkgrid") # Usar darkgrid que se ve mejor que whitegrid a veces

    # Figura 1: Evolución Temporal de V
    fig1, ax1 = plt.subplots(figsize=(10, 5))
    steps_prod = np.arange(len(V_history))
    ax1.plot(steps_prod, V_history, '-', lw=0.5, alpha=0.7, label='V(ciclo)')
    ax1.axhline(V_avg, color='r', linestyle='-', lw=2, label=f'<V>_sim = {V_avg:.3e} m$^3$')
    ax1.axhline(V_ideal_ref, color='g', linestyle='--', lw=2, label=f'V_ideal(ref) = {V_ideal_ref:.3e} m$^3$')
    ax1.set_xlabel('Ciclo de Monte Carlo (Producción)')
    ax1.set_ylabel('Volumen (m$^3$)')
    ax1.set_title(f'Evolución del Volumen NpT (N={N_plot}, P={P_plot:.2e} Pa, T={T_plot} K)')
    ax1.legend()
    ax1.grid(True)
    ax1.ticklabel_format(axis='y', style='sci', scilimits=(-3,4)) # Ajustar formato científico
    plt.tight_layout()
    plt.savefig('npt_hs_V_vs_step.png', dpi=300)

    # Figura 2: Histograma de V
    fig2, ax2 = plt.subplots(figsize=(8, 6))
    if len(V_history) > 1: # Solo graficar si hay datos
        sns.histplot(V_history, kde=True, stat='density', bins=30, ax=ax2,
                     label='Distribución V (Sim.)', alpha=0.7)
    ax2.axvline(V_avg, color='r', linestyle='-', lw=2, label=f'<V>_sim = {V_avg:.3e}')
    ax2.axvline(V_ideal_ref, color='g', linestyle='--', lw=2, label='V_ideal(ref)')
    ax2.set_xlabel('Volumen (m$^3$)')
    ax2.set_ylabel('Densidad de Probabilidad P(V)')
    ax2.set_title('Histograma del Volumen')
    ax2.legend()
    ax2.grid(True)
    ax2.ticklabel_format(axis='x', style='sci', scilimits=(-3,4))
    plt.tight_layout()
    plt.savefig('npt_hs_V_histogram.png', dpi=300)

    # Figura 3: Función g(r) (si se calculó)
    if calc_g_r and radii is not None and g_r is not None and radii.size > 0 and g_r.size > 0 and np.any(g_r > 0):
         fig3, ax3 = plt.subplots(figsize=(8, 6))
         rho_avg_plot = N_plot / V_avg if V_avg > 0 else 0
         vol_esfera_plot = (4./3.)*np.pi*(diametro_plot/2.0)**3 if DIM==3 else np.pi*(diametro_plot/2.0)**2
         eta_avg_plot = rho_avg_plot * vol_esfera_plot
         ax3.plot(radii / diametro_plot, g_r, 'o-', markersize=4, linewidth=1.5, label='g(r) Simulación NpT')
         ax3.axhline(1.0, color='grey', linestyle='--', label='Gas Ideal (g(r)=1)')
         ax3.axvline(1.0, color='black', linestyle=':', label='Contacto (r=$\sigma$)')
         ax3.set_xlabel('Distancia Normalizada ($r / \sigma$)')
         ax3.set_ylabel('Función de Distribución Radial $g(r)$')
         ax3.set_title(f'g(r) Esferas Duras NpT (N={N_plot}, <$\\eta$>={eta_avg_plot:.3f})')
         # Ajustar r_max basado en el L promedio o el inicial? Usamos el fijo de la sim
         ax3.set_xlim(0, r_max_g_r / diametro_plot)
         ax3.set_ylim(bottom=-0.1) # Permitir ver g(r) cerca de 0
         ax3.legend()
         ax3.grid(True)
         plt.tight_layout()
         plt.savefig('npt_hs_g_r.png', dpi=300)
    elif calc_g_r:
         print("Advertencia: No se generaron datos válidos de g(r) para graficar.")


    # Figura 4: Configuración Final 3D (Opcional)
    if positions_plot.shape[0] > 0 and DIM == 3:
        fig4 = plt.figure(figsize=(8, 8))
        ax4 = fig4.add_subplot(111, projection='3d')
        ax4.scatter(positions_plot[:, 0], positions_plot[:, 1], positions_plot[:, 2], s=20, alpha=0.7)
        ax4.set_xlim(0, L_final); ax4.set_ylim(0, L_final); ax4.set_zlim(0, L_final)
        ax4.set_xlabel(f'X ($\\times 10^{{{int(math.log10(L_final)) if L_final>0 else 0}}}$ m)');
        ax4.set_ylabel(f'Y ($\\times 10^{{{int(math.log10(L_final)) if L_final>0 else 0}}}$ m)');
        ax4.set_zlabel(f'Z ($\\times 10^{{{int(math.log10(L_final)) if L_final>0 else 0}}}$ m)');
        # Simplificar formato de ejes
        ax4.ticklabel_format(axis='x', style='sci', scilimits=(0,0), useMathText=True)
        ax4.ticklabel_format(axis='y', style='sci', scilimits=(0,0), useMathText=True)
        ax4.ticklabel_format(axis='z', style='sci', scilimits=(0,0), useMathText=True)

        ax4.set_title(f'Configuración Final NpT HS (N={N_plot}, L={L_final:.2e} m)')
        plt.tight_layout()
        plt.savefig('npt_hs_final_config.png', dpi=300)

    print("Gráficos generados y guardados como .png")
    plt.show()


# --- Ejecución Principal ---
if __name__ == "__main__":
    # Ejecutar la simulación
    V_hist_final, V_prom, V_stdev, pos_fin, radii_fin, g_r_fin = run_simulation_npt_hs(
        N, T, P, V_inicial, DIAMETRO_ESFERA, n_steps, eq_fraction,
        delta_pos_max, delta_lnV_max
    )

    # Obtener L final para graficar configuración
    L_fin = current_L # El valor global final de L

    # Graficar los resultados si hay datos de producción
    if V_hist_final.size > 0:
        plot_results_npt_hs(V_hist_final, V_prom, V_stdev, V_ideal_ref, N, P, T,
                           pos_fin, L_fin, radii_fin, g_r_fin, DIAMETRO_ESFERA)
    else:
        print("No se generaron datos de producción para graficar.")