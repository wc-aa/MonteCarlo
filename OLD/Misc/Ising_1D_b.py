# -*- coding: utf-8 -*-
"""
Spyder Editor

This is a temporary script file.
"""

#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Simulación del Modelo de Ising 1D mediante Monte Carlo (Algoritmo de Metropolis)
con campo externo h y comparación con la solución analítica exacta.

Autor: Físico Computacional Experto (Rol Simulado)
Fecha: 2023-10-27
Modificado: 2023-10-27 (para incluir h != 0)
"""

import numpy as np
import matplotlib.pyplot as plt
import random
from tqdm import tqdm # Progress bar for loops

# --- Constantes Físicas (simplificadas) ---
kb = 1.0  # Constante de Boltzmann en unidades reducidas
J = 1.0   # Constante de acoplamiento (J>0 ferromagnético)

# --- Parámetros de Simulación ---
N = 150          # Número de espines en la cadena
h = 0.0         # <<<--- Campo magnético externo (AHORA PUEDE SER NO NULO)
mc_steps = 150000 # Pasos de Monte Carlo por cada temperatura (para medición)
eq_steps = 30000  # Pasos de Monte Carlo para termalización (aumentado un poco)

# Rango de Temperaturas para simular
n_temps = 60 # Número de puntos de temperatura
T_min = 0.1
T_max = 6.0
temperatures = np.linspace(T_min, T_max, n_temps)

#================================================
# Funciones del Modelo de Ising y Monte Carlo
#================================================

def initialize_spins(N):
    """Inicializa una configuración de espines aleatoria."""
    # Estado inicial aleatorio: cada espín es +1 o -1 con igual probabilidad
    spins = np.random.choice([-1, 1], size=N)
    # O empezar ordenado (ferro o para):
    # spins = np.ones(N) # Estado inicial ordenado (puede termalizar más rápido a T bajas)
    return spins

def calculate_energy(spins, N, J, h):
    """Calcula la energía total de una configuración de espines dada.
       Aplica condiciones de frontera periódicas (PBC)."""
    energy = 0.0
    for i in range(N):
        # Interacción con el vecino de la derecha (PBC)
        neighbor_right = spins[(i + 1) % N]
        energy += -J * spins[i] * neighbor_right
        # Interacción con el campo externo
        energy += -h * spins[i]
    # Nota: La interacción J*s_N*s_1 está incluida por el término N-1
    # y el uso de (i+1)%N. El campo h*s_i se suma para todos los i.
    return energy

def calculate_magnetization(spins):
    """Calcula la magnetización total de la configuración."""
    return np.sum(spins)

def metropolis_step(spins, N, J, h, beta):
    """Realiza un único paso de Monte Carlo usando el algoritmo de Metropolis."""
    # 1. Elegir un espín al azar
    idx = random.randint(0, N - 1)

    # 2. Calcular el cambio de energía si se invierte el espín s_i
    s_i = spins[idx]
    s_left = spins[(idx - 1 + N) % N]  # Vecino izquierdo con PBC
    s_right = spins[(idx + 1) % N]     # Vecino derecho con PBC

    # Delta E = E_final - E_inicial = 2*J*s_i*(s_{i-1} + s_{i+1}) + 2*h*s_i
    delta_E = 2.0 * s_i * (J * (s_left + s_right) + h)

    # 3. Criterio de aceptación de Metropolis
    if delta_E < 0 or random.random() < np.exp(-beta * delta_E):
        spins[idx] *= -1  # Invertir el espín (aceptar el cambio)
        accepted = True
    else:
        accepted = False # Rechazar el cambio

    return accepted, delta_E # Devuelve si fue aceptado y el cambio de E

def run_simulation(N, J, h, temp, mc_steps, eq_steps):
    """
    Ejecuta la simulación de Monte Carlo para una temperatura dada.
    Devuelve propiedades promedio por espín: (E/N, M/N, Cv/N, Chi/N)
    """
    spins = initialize_spins(N)
    if temp <= 0: # Manejar caso T=0 explícitamente si es necesario
      print("Warning: Temperature is zero or negative.")
      # Podríamos devolver estado base directamente, pero evitamos T<=0 en el bucle principal
      return np.nan, np.nan, np.nan, np.nan
      
    beta = 1.0 / (kb * temp)

    # Variables para almacenar mediciones
    energy_samples = []
    magnetization_samples = []

    # 1. Bucle de Termalización (sin medir)
    current_E = calculate_energy(spins, N, J, h) # Calcular energía inicial
    for _ in range(eq_steps):
        accepted, delta_E = metropolis_step(spins, N, J, h, beta)
        if accepted:
            current_E += delta_E # Actualizar energía eficientemente

    # 2. Bucle de Medición
    for step in range(mc_steps):
        # Realizar N intentos de flip (un "barrido" de MC)
        accepted_count = 0
        total_delta_E = 0
        for _ in range(N): # Un barrido equivale a N intentos de flip
            accepted, delta_E = metropolis_step(spins, N, J, h, beta)
            if accepted:
               current_E += delta_E # Actualizar energía total

        # Medir después de cada barrido (N intentos)
        energy_samples.append(current_E)
        # Recalcular magnetización sólo cuando medimos
        magnetization_samples.append(calculate_magnetization(spins))


    # 3. Calcular promedios y fluctuaciones
    energies = np.array(energy_samples)
    magnetizations = np.array(magnetization_samples)

    # Promedios de Energía y Magnetización (total)
    E_avg = np.mean(energies)
    M_avg = np.mean(magnetizations) # Usamos M promedio directamente (no el absoluto si h!=0)

    # Promedios de los cuadrados
    E2_avg = np.mean(energies**2)
    M2_avg = np.mean(magnetizations**2)

    # Calcular Calor Específico (por espín)
    # C_v / N = (<E_tot^2> - <E_tot>^2) / (N * kb * T^2)
    C_v_per_spin = (E2_avg - E_avg**2) / (N * kb * temp**2)

    # Calcular Susceptibilidad Magnética (por espín)
    # Chi / N = (<M_tot^2> - <M_tot>^2) / (N * kb * T)
    # Esta fórmula de fluctuaciones sigue siendo válida para h!=0
    Chi_per_spin = (M2_avg - M_avg**2) / (N * kb * temp)

    # Devolver valores promedio por espín
    return E_avg / N, M_avg / N, C_v_per_spin, Chi_per_spin


#================================================
# Funciones de la Solución Analítica Exacta (1D, h GENERAL)
#================================================

def get_analytical_lambda_plus(J, h, temp, kb=1.0):
    """Calcula el autovalor mayor de la matriz de transferencia."""
    if temp <= 0: return np.inf # Evitar división por cero y manejar límite
    beta = 1.0 / (kb * temp)
    term_B_sqrt = np.sqrt(np.exp(2*beta*J) * np.sinh(beta*h)**2 + np.exp(-2*beta*J))
    lambda_plus = np.exp(beta*J) * np.cosh(beta*h) + term_B_sqrt
    return lambda_plus, beta, term_B_sqrt

def analytical_energy_h(J, h, temp, kb=1.0):
    """Energía interna por espín exacta para Ising 1D (h general)."""
    if temp <= 0:
        # A T=0, si h=0, E=-J. Si h!=0, todos los espines se alinean con h.
        # E = -J*N*(1) - h*N*sign(h) -> E/N = -J - h*sign(h)
        return -J - abs(h) # Asumiendo J>0. Si J<0, E=+J - abs(h). Simplificamos a -J - abs(h) para J=1.
    
    lambda_plus, beta, term_B_sqrt = get_analytical_lambda_plus(J, h, temp, kb)
    if lambda_plus == 0 or term_B_sqrt == 0: return np.nan # Evitar división por cero

    # Derivada de A = exp(beta*J)*cosh(beta*h)
    dA_dbeta = J * np.exp(beta*J) * np.cosh(beta*h) + h * np.exp(beta*J) * np.sinh(beta*h)
    
    # Derivada de B = exp(2*beta*J)*sinh^2(beta*h) + exp(-2*beta*J)
    dB_dbeta = (2 * J * np.exp(2*beta*J) * np.sinh(beta*h)**2 +
                np.exp(2*beta*J) * 2 * np.sinh(beta*h) * h * np.cosh(beta*h) -
                2 * J * np.exp(-2*beta*J))
                
    # Derivada de lambda_+ = dA/dbeta + (1 / (2*sqrt(B))) * dB/dbeta
    dlambda_dbeta = dA_dbeta + (1.0 / (2.0 * term_B_sqrt)) * dB_dbeta
    
    # Energía u = - d(ln(lambda_+))/dbeta = -(1/lambda_+) * dlambda_+ / dbeta
    energy = -(1.0 / lambda_plus) * dlambda_dbeta
    return energy

def analytical_magnetization_h(J, h, temp, kb=1.0):
    """Magnetización por espín exacta para Ising 1D (h general)."""
    if temp <= 0:
        return np.sign(h) if h != 0 else 0.0 # Asumiendo J>0 para h=0
        # Para ser más preciso en h=0, T=0, es +/- 1 (degenerado)
    
    beta = 1.0 / (kb * temp)
    # Fórmula m = sinh(beta*h) / sqrt(sinh^2(beta*h) + exp(-4*beta*J))
    # Cuidado con h=0 exacto numéricamente si beta es grande
    if h == 0.0: return 0.0

    sinh_bh = np.sinh(beta * h)
    exp_m4bj = np.exp(-4.0 * beta * J)
    denominator = np.sqrt(sinh_bh**2 + exp_m4bj)
    if denominator == 0: return np.sign(h) # Límite T->0 o J->inf
    
    return sinh_bh / denominator

def analytical_susceptibility_h(J, h, temp, kb=1.0):
    """Susceptibilidad magnética por espín exacta para Ising 1D (h general)."""
    if temp <= 0: return np.inf # Diverge a T=0 si J>0, h=0. O es 0 si T=0, h!=0? Derivada es 0.
    
    beta = 1.0 / (kb * temp)
    # Fórmula chi = beta * cosh(beta*h) * exp(-4*beta*J) / (sinh^2(beta*h) + exp(-4*beta*J))^(3/2)
    
    cosh_bh = np.cosh(beta * h)
    sinh_bh_sq = np.sinh(beta * h)**2
    exp_m4bj = np.exp(-4.0 * beta * J)
    
    denominator_base = sinh_bh_sq + exp_m4bj
    if denominator_base <= 0: # Evitar problemas numéricos
         return np.inf if h==0 else 0.0 # Aprox T=0. Chi diverge si h=0, es 0 si h!=0.

    susceptibility = (beta * cosh_bh * exp_m4bj) / (denominator_base**(1.5))
    return susceptibility

def analytical_specific_heat_h(J, h, temp, kb=1.0):
    """Calor específico por espín exacto para Ising 1D (h general).
       NOTA: La derivación es compleja. Usaremos la fórmula para h=0
       y omitiremos la curva analítica para h!=0 en el gráfico."""
    if h != 0:
        # La fórmula exacta requiere la segunda derivada de ln(lambda_+)
        # lo cual es muy tedioso. Devolvemos NaN para indicar que no se calcula.
        return np.nan
    else:
        # Usamos la fórmula conocida para h=0
        if temp <= 0: return 0.0
        beta = 1.0 / (kb * temp)
        term = beta * J
        cosh_term = np.cosh(term)
        if cosh_term == 0: return np.nan # Evitar división por cero
        return kb * (term**2) / (cosh_term**2)


#================================================
# Ejecución Principal y Gráficos
#================================================

if __name__ == "__main__":

    print(f"Iniciando simulación del Modelo de Ising 1D")
    print(f"Parámetros: N={N}, J={J}, h={h}, MC Steps/T={mc_steps}, Eq Steps/T={eq_steps}")

    # Almacenar resultados de la simulación
    sim_E = np.zeros(n_temps)
    sim_M = np.zeros(n_temps)
    sim_Cv = np.zeros(n_temps)
    sim_Chi = np.zeros(n_temps)

    # Almacenar resultados analíticos
    ana_E = np.zeros(n_temps)
    ana_M = np.zeros(n_temps)
    ana_Cv = np.zeros(n_temps)
    ana_Chi = np.zeros(n_temps)

    # Bucle sobre las temperaturas
    for i, T in enumerate(tqdm(temperatures, desc="Simulando Temperaturas")):
        # Ejecutar simulación
        sim_E[i], sim_M[i], sim_Cv[i], sim_Chi[i] = run_simulation(N, J, h, T, mc_steps, eq_steps)

        # Calcular soluciones analíticas (para h general)
        ana_E[i] = analytical_energy_h(J, h, T, kb)
        ana_M[i] = analytical_magnetization_h(J, h, T, kb)
        ana_Cv[i] = analytical_specific_heat_h(J, h, T, kb) # Devolverá NaN si h!=0
        ana_Chi[i] = analytical_susceptibility_h(J, h, T, kb)

    print("Simulación completada.")

    # --- Generación de Gráficos ---
    print("Generando gráficos...")
    # plt.style.use('seaborn-v0_8-darkgrid') # Estilo de gráfico agradable
    plt.style.use('ggplot') # Otro estilo popular

    # Crear figura con subplots
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle(f'Modelo de Ising 1D (N={N}, J={J}, h={h})', fontsize=16)

    # Gráfico 1: Energía Interna
    ax = axes[0, 0]
    ax.plot(temperatures, sim_E, 'o', markersize=4, label='Simulación MC')
    ax.plot(temperatures, ana_E, '-', linewidth=2, label='Solución Exacta')
    ax.set_xlabel('Temperatura ($k_B T / J$)')
    ax.set_ylabel('Energía Interna ($E/NJ$)')
    ax.set_title('Energía Interna por Espín')
    ax.legend()
    ax.grid(True)

    # Gráfico 2: Magnetización
    ax = axes[0, 1]
    ax.plot(temperatures, sim_M, 'o', markersize=4, label='Simulación MC')
    ax.plot(temperatures, ana_M, '-', linewidth=2, label='Solución Exacta')
    ax.set_xlabel('Temperatura ($k_B T / J$)')
    ax.set_ylabel('Magnetización ($M/N$)')
    ax.set_title('Magnetización por Espín')
    # ax.set_ylim(-1.1, 1.1) # Asegurar rango [-1, 1]
    ax.legend()
    ax.grid(True)

    # Gráfico 3: Calor Específico
    ax = axes[1, 0]
    ax.plot(temperatures, sim_Cv, 'o', markersize=4, label='Simulación MC')
    if h == 0: # Solo graficar analítica si h=0
        ax.plot(temperatures, ana_Cv, '-', linewidth=2, label='Solución Exacta (h=0)')
        ax.legend()
    else:
         ax.legend(['Simulación MC']) # Leyenda simple si h!=0
    ax.set_xlabel('Temperatura ($k_B T / J$)')
    ax.set_ylabel('Calor Específico ($C_v / N k_B$)')
    ax.set_title('Calor Específico por Espín')
    ax.grid(True)

    # Gráfico 4: Susceptibilidad Magnética
    ax = axes[1, 1]
    ax.plot(temperatures, sim_Chi, 'o', markersize=4, label='Simulación MC')
    ax.plot(temperatures, ana_Chi, '-', linewidth=2, label='Solución Exacta')
    ax.set_xlabel('Temperatura ($k_B T / J$)')
    ax.set_ylabel('Susceptibilidad ($\chi J / N$)')
    ax.set_title('Susceptibilidad Magnética por Espín')
    # Ajustar límites si es necesario para ver mejor el pico
    # max_chi_sim = np.max(sim_Chi[np.isfinite(sim_Chi)]) if np.any(np.isfinite(sim_Chi)) else 1
    # max_chi_ana = np.max(ana_Chi[np.isfinite(ana_Chi)]) if np.any(np.isfinite(ana_Chi)) else 1
    # ax.set_ylim(0, max(max_chi_sim, max_chi_ana) * 1.1)
    ax.legend()
    ax.grid(True)


    plt.tight_layout(rect=[0, 0.03, 1, 0.95]) # Ajustar layout para título general
    plt.savefig(f'ising1d_N{N}_h{h}.png')
    print(f"Gráficos guardados como ising1d_N{N}_h{h}.png")
    plt.show() # Mostrar gráficos en pantalla si es posible