import numpy as np
import matplotlib.pyplot as plt

# Parámetros iniciales del sistema
N = 10          # Número de partículas
T = 273          # Temperatura (K)
P = 1e5          # Presión constante (Pa)
k_B = 1.38e-23   # Constante de Boltzmann (J/K)

# Volumen inicial y caja cúbica
V = 1e-24
L = V**(1/3)
positions = np.random.uniform(0, L, (N, 3))

# Parámetros de simulación
num_steps = 1000000
delta_move = 0.01 * L
delta_vol = 0.01 * V
beta = 1 / (k_B * T)

# Contadores de movimientos aceptados
accepted_moves = 0
accepted_volume_moves = 0

volume_evolution = []

for step in range(num_steps):
    if np.random.rand() < 0.5:
        # Movimiento de partícula
        i = np.random.randint(N)
        old_pos = positions[i].copy()
        new_pos = old_pos + np.random.uniform(-delta_move, delta_move, size=3)

        if np.all(new_pos >= 0) and np.all(new_pos <= L):
            positions[i] = new_pos
            accepted_moves += 1

    else:
        # Intentar variación del volumen
        delta_V = np.random.uniform(-delta_vol, delta_vol)
        V_new = V + delta_V

        if V_new > 0:
            L_new = V_new**(1/3)

            # Para gas ideal: Delta U = 0
            delta_U = 0

            # Cálculo del factor de aceptación (gas ideal, incluye término PΔV y factor entrópico N log(V))
            p_accept = min(1, np.exp(-beta * (P * delta_V) + N * np.log(V_new / V)))

            if np.random.rand() < p_accept:
                # Aceptar nuevo volumen y escalar posiciones
                scale_factor = L_new / L
                positions *= scale_factor
                V = V_new
                L = L_new
                accepted_volume_moves += 1

    if step % 100 == 0:
        volume_evolution.append(V)

# Resultados finales
mean_volume = np.mean(volume_evolution[int(len(volume_evolution)/2):])

acceptance_ratio = (accepted_moves / num_steps)
acceptance_volume_ratio = (accepted_volume_moves / num_steps)
# Cálculo teórico del volumen ideal
V_teorico = (N * k_B * T) / P

# Impresión de los resultados comparativos
print("\n--- Comparación con volumen ideal teórico ---")
print(f"Volumen teórico del gas ideal: {V_teorico:.2e} m³")
print(f"Volumen promedio obtenido en simulación: {mean_volume:.2e} m³")
print(f"Diferencia porcentual: {abs(mean_volume - V_teorico) / V_teorico:.2%}")

print(f"Volumen promedio final: {mean_volume:.2e} m³")
print(f"Razón de aceptación de movimientos: {acceptance_ratio:.2%}")
print(f"Razón de aceptación de movimientos de volumen: {acceptance_volume_ratio:.2%}")

# Gráfica evolución del volumen
plt.figure(figsize=(8, 6))
plt.plot(np.arange(len(volume_evolution)), volume_evolution, color='purple', alpha=0.7)
plt.xlabel("Pasos de simulación (cada 100 pasos)")
plt.ylabel("Volumen (m³)")
plt.title("Evolución del volumen en el ensamble NpT (Gas Ideal)")
plt.grid(True)
plt.show()
