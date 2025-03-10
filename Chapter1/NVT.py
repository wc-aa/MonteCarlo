import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial.distance import pdist, squareform

# Parámetros del sistema
N = 400          # Número de partículas
T = 273          # Temperatura (K)
k_B = 1.38e-23   # Constante de Boltzmann (J/K)

# Volumen fijo (elegido arbitrariamente)
V = 1e-24        # Volumen en m³
L = V**(1/3)     # Longitud de la caja cúbica

# Inicializar posiciones aleatorias dentro de la caja
positions = np.random.uniform(0, L, size=(N, 3))

# Parámetros de la simulación Monte Carlo
num_steps = 500000
delta_move = 0.01 * L
beta = 1 / (k_B * T)

accepted_moves = 0

for step in range(num_steps):
    # Seleccionar una partícula al azar
    i = np.random.randint(N)
    old_pos = positions[i].copy()
    
    # Proponer un nuevo movimiento aleatorio
    new_pos = old_pos + np.random.uniform(-delta_move, delta_move, size=3)
    
    # Aplicar condiciones periódicas de contorno (PBC)
    new_pos = np.mod(new_pos, L)
    
    # Aceptar el movimiento
    positions[i] = new_pos
    accepted_moves += 1

# Resultados
final_positions = positions
mean_x = np.mean(final_positions[:,0])
acceptance_ratio = (accepted_moves / num_steps) * 100
print("Promedio de la coordenada x:", mean_x)
print(f"Porcentaje de pasos aceptados: {acceptance_ratio:.2f}%")

# Graficar histogramas de las posiciones en X, Y y Z
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

axes[0].hist(final_positions[:,0], bins=30, density=True, alpha=0.7, color='blue')
axes[0].set_xlabel("Posición X (m)")
axes[0].set_ylabel("Densidad de frecuencia")
axes[0].set_title("Distribución de la posición X")
axes[0].axvline(mean_x, color='red', linestyle='--', label=f"Media X: {mean_x:.3e} m")
axes[0].legend()

axes[1].hist(final_positions[:,1], bins=30, density=True, alpha=0.7, color='green')
axes[1].set_xlabel("Posición Y (m)")
axes[1].set_ylabel("Densidad de frecuencia")
axes[1].set_title("Distribución de la posición Y")

axes[2].hist(final_positions[:,2], bins=30, density=True, alpha=0.7, color='orange')
axes[2].set_xlabel("Posición Z (m)")
axes[2].set_ylabel("Densidad de frecuencia")
axes[2].set_title("Distribución de la posición Z")

plt.show()

# Calcular la función de distribución radial g(r) con normalización
bin_edges = np.linspace(0, L/2, 50)
distances = pdist(final_positions)
hist, _ = np.histogram(distances, bins=bin_edges, density=False)

# Normalizar dividiendo por el volumen del anillo esférico correspondiente
dr = bin_edges[1] - bin_edges[0]
volumes = 4/3 * np.pi * (bin_edges[1:]**3 - bin_edges[:-1]**3)
number_density = N / V
g_r = hist / (volumes * number_density * N)

plt.figure(figsize=(8,6))
plt.plot(bin_edges[:-1], g_r, marker='o', linestyle='-', color='purple')
plt.xlabel("Distancia r (m)")
plt.ylabel("g(r)")
plt.title("Función de distribución radial g(r) con normalización")
plt.show()
