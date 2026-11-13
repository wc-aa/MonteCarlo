#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Mar 16 16:08:02 2025

@author: aalbesa
"""

import numpy as np
import matplotlib.pyplot as plt

# Parámetros del sistema
N = 400          # Número de partículas
T = 273          # Temperatura (K)
k_B = 1.38e-23   # Constante de Boltzmann (J/K)

# Volumen fijo: se asume un cubo de lado L
V = 1e-24        # Volumen en m^3
L = V**(1/3)     # Longitud de la caja cúbica

# Inicializar posiciones aleatorias dentro de la caja
positions = np.random.uniform(0, L, size=(N, 3))

# Parámetros de la simulación Monte Carlo
num_steps = 100000
delta_move = 0.01 * L
beta = 1 / (k_B * T)

accepted_moves = 0

for step in range(num_steps):
    # Seleccionar una partícula al azar
    i = np.random.randint(N)
    old_pos = positions[i].copy()
    
    # Proponer un nuevo movimiento aleatorio
    new_pos = old_pos + np.random.uniform(-delta_move, delta_move, size=3)
    
    # Verificar que la partícula permanezca dentro de la caja
    if np.all(new_pos >= 0) and np.all(new_pos <= L):
        # Para el gas ideal U=0 => Delta U=0 => aceptación siempre
        positions[i] = new_pos
        accepted_moves += 1

# Resultados
final_positions = positions
mean_x = np.mean(final_positions[:,0])
acceptance_ratio = (accepted_moves / num_steps) * 100

print("Promedio de la coordenada x:", mean_x)
print(f"Porcentaje de pasos aceptados: {acceptance_ratio:.2f}%")

# Graficar el histograma de las posiciones en x
plt.figure(figsize=(8,6))
plt.hist(final_positions[:,0], bins=30, density=True, alpha=0.7, color='blue')
plt.xlabel("Posición X (m)")
plt.ylabel("Densidad de frecuencia")
plt.title("Distribución de la posición X de las partículas (NVT, Gas Ideal)")
plt.axvline(mean_x, color='red', linestyle='--', label=f"Media X: {mean_x:.3e} m")
plt.legend()
plt.show()

# Añadir curva teórica al histograma
x_teorica = np.linspace(0, L, 100)
y_teorica = np.full_like(x_teorica, 1/L)  # Distribución uniforme (1/L para densidad normalizada)

plt.figure(figsize=(8,6))
plt.hist(final_positions[:,0], bins=30, density=True, alpha=0.7, color='blue', label='Simulación')
plt.plot(x_teorica, y_teorica, 'k--', linewidth=2, label='Distribución teórica')
plt.xlabel("Posición X (m)")
plt.ylabel("Densidad de frecuencia")
plt.title("Distribución posición X comparada con teoría (Gas Ideal)")
plt.legend()
plt.show()
fig = plt.figure(figsize=(8,8))
ax = fig.add_subplot(111, projection='3d')
ax.scatter(final_positions[:,0], final_positions[:,1], final_positions[:,2], s=10, alpha=0.6)
ax.set_xlabel('X (m)')
ax.set_ylabel('Y (m)')
ax.set_zlabel('Z (m)')
ax.set_title('Distribución final de partículas (3D)')
plt.show()

