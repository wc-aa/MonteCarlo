import numpy as np
import matplotlib.pyplot as plt

# Parámetros del modelo
N = 50             # Número de espines
J = 1.0            # Constante de interacción
h = 0.0            # Campo externo (se puede modificar)
T = 0.01            # Temperatura
steps = 10000      # Número total de pasos Monte Carlo
interval = 1000    # Intervalo para mostrar y registrar el estado

beta = 1.0 / T

# Función para calcular la energía total (con condiciones periódicas)
def energy_total(spins, J, h):
    energy = -J * np.sum(spins * np.roll(spins, -1)) - h * np.sum(spins)
    return energy

# Estado inicial: configuración aleatoria de espines (-1 o 1)
spins = np.random.choice([-1, 1], size=N)
print("Estado inicial de espines (aleatorio):")
print(spins)

# Listas para almacenar los resultados en cada intervalo
mag_list = []
energy_list = []
steps_list = []

# Simulación Monte Carlo usando el algoritmo de Metropolis
for step in range(steps):
    # Seleccionar aleatoriamente un espín para intentar invertirlo
    i = np.random.randint(0, N)
    
    # Calcular el cambio de energía ΔE al invertir el espín en la posición i
    dE = 2 * J * spins[i] * (spins[(i-1) % N] + spins[(i+1) % N]) + 2 * h * spins[i]
    
    # Aplicar el criterio de Metropolis
    if dE <= 0 or np.random.rand() < np.exp(-beta * dE):
        spins[i] = -spins[i]
    
    # Cada 'interval' pasos se registra y se imprime el estado actual
    if step % interval == 0:
        mag = np.sum(spins) / N       # Magnetización promedio
        energy = energy_total(spins, J, h)
        mag_list.append(mag)
        energy_list.append(energy)
        steps_list.append(step)
        print(f"Paso {step}:")
        print("  Estado de espines:", spins)
        print(f"  Magnetización = {mag:.3f}, Energía = {energy:.3f}")

# Estado final de los espines
print("Estado final de espines:")
print(spins)

# Graficar la evolución de la magnetización y la energía
plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.plot(steps_list, mag_list, marker='o')
plt.xlabel("Paso")
plt.ylabel("Magnetización")
plt.title("Evolución de la magnetización")

plt.subplot(1, 2, 2)
plt.plot(steps_list, energy_list, marker='o', color='red')
plt.xlabel("Paso")
plt.ylabel("Energía")
plt.title("Evolución de la energía")

plt.tight_layout()
plt.show()
