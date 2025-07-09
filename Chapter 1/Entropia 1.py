import math
import numpy as np
import matplotlib.pyplot as plt

def statistical_entropy_simulation(N):
    """
    Calcula y visualiza las propiedades estadísticas y la entropía
    para un sistema de N partículas en una caja dividida en dos.

    Args:
        N (int): El número total de partículas en el sistema.
    """
    
    # Constante de Boltzmann en J/K
    k_B = 1.380649e-23

    # --- Cálculos ---
    
    n_left_values = np.arange(N + 1)
    
    # Omega (Ω) - Se calcula usando enteros de Python para manejar números grandes
    omegas = [math.comb(N, k) for k in n_left_values]
    
    # Convertir a array de NumPy, especificando dtype=object para los enteros grandes
    omegas_array = np.array(omegas, dtype=object)
    
    # El número total de microestados posibles es 2^N
    total_microstates = 2**N
    
    # La probabilidad de cada macroestado
    probabilities = omegas_array / total_microstates
    
    # ***** CORRECCIÓN CLAVE PARA NÚMEROS GRANDES *****
    # La entropía de Boltzmann es S = k_B * ln(Omega)
    # Aplicamos math.log a cada elemento de la lista de omegas
    # Usamos una list comprehension para asegurar que funciona con los enteros grandes de Python
    entropies = np.array([k_B * math.log(omega) for omega in omegas])

    # --- Impresión de Resultados ---
    
    print(f"--- Análisis para un sistema de N = {N} partículas ---")
    # ... (el resto del código de impresión no necesita cambios) ...
    # Encontrar el macroestado más probable
    max_prob_index = np.argmax(probabilities)
    most_probable_n_left = n_left_values[max_prob_index]
    max_omega = omegas[max_prob_index]
    max_entropy = entropies[max_prob_index]
    
    print("\n--- Estado de Equilibrio (Más Probable) ---")
    print(f"El macroestado más probable es con {most_probable_n_left} partículas a la izquierda.")
    print(f"Número de microestados (Ω_max): {max_omega:.4e}")
    print(f"Probabilidad: {float(probabilities[max_prob_index]):.4f}") # Convertir a float para formatear
    print(f"Entropía (S_max): {max_entropy:.4e} J/K")
    
    # --- Cálculo del Cambio de Entropía en Expansión Libre ---
    S_initial = 0
    S_final = max_entropy
    delta_S = S_final - S_initial
    
    # ***** CORRECCIÓN CLAVE PARA NÚMEROS GRANDES *****
    # Usamos math.log para la consistencia
    delta_S_theoretical = N * k_B * math.log(2)

    print("\n--- Expansión Libre (V -> 2V) ---")
    print(f"Entropía inicial (todas a la izquierda, S_inicial): {S_initial:.4e} J/K")
    print(f"Entropía final (equilibrio, S_final): {S_final:.4e} J/K")
    print(f"Cambio de Entropía (ΔS): {delta_S:.4e} J/K")
    print(f"Valor teórico (N*k_B*ln(2)): {delta_S_theoretical:.4e} J/K")

    # --- Visualización ---
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

    # Gráfico de Probabilidad
    ax1.bar(n_left_values, probabilities.astype(float), color='skyblue', edgecolor='black')
    ax1.set_ylabel('Probabilidad del Macroestado')
    ax1.set_title(f'Distribución de Probabilidad para N = {N} partículas')
    ax1.grid(axis='y', linestyle='--', alpha=0.7)

    # Gráfico de Entropía
    ax2.plot(n_left_values, entropies / k_B, 'o-', color='crimson', markersize=5)
    ax2.set_xlabel('Número de partículas en la mitad izquierda ($n_L$)')
    ax2.set_ylabel('Entropía ($S/k_B$)')
    ax2.set_title(f'Entropía de Boltzmann para N = {N} partículas')
    ax2.grid(linestyle='--', alpha=0.7)

    plt.tight_layout()
    plt.show()

# --- Ejecutar la simulación ---
if __name__ == '__main__':
    # Ahora funciona perfectamente con números grandes
    N_particles = 32
    statistical_entropy_simulation(N_particles)