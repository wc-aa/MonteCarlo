import numpy as np
import random
import math
import matplotlib.pyplot as plt

# Parámetros del modelo en 1D
L = 50           # Número de sitios en la red 1D
T = 1.0          # Temperatura (unidades reducidas)
beta = 1.0 / T   # Factor beta

# Rango de potencial químico a explorar (unidades reducidas)
mu_values = np.linspace(-5, 5, 10)  # Ajusta la cantidad de puntos según tu preferencia

# Número de pasos Monte Carlo para cada valor de μ
MC_steps = 15000

# Listas para almacenar resultados
occupancies = []            # Fracción de sitios ocupados simulada para cada μ
theta_teorico = []          # Fracción de sitios ocupados teórica para cada μ
lattice_configurations = [] # Guardar la configuración final de cada simulación

# --- Simulación para cada valor de μ ---
for mu in mu_values:
    # Inicializar la red 1D de forma aleatoria (0: vacío, 1: ocupado)
    lattice = [random.choice([0, 1]) for _ in range(L)]
    
    # Realizar MC_steps pasos de Monte Carlo
    for step in range(MC_steps):
        # Elegir un sitio aleatorio
        i = random.randint(0, L - 1)
        state = lattice[i]
        
        if state == 0:
            # Intento de ocupación (0 -> 1), ΔE = -μ
            dE = -mu
            # Criterio de Metropolis: min(1, exp(-beta * dE)) = min(1, exp(beta * mu))
            if dE < 0 or random.random() < math.exp(-beta * dE):
                lattice[i] = 1
        else:
            # Intento de vaciado (1 -> 0), ΔE = μ
            dE = mu
            # Criterio de Metropolis: min(1, exp(-beta * dE)) = min(1, exp(-beta * mu))
            if dE < 0 or random.random() < math.exp(-beta * dE):
                lattice[i] = 0
    
    # Calcular la fracción de sitios ocupados (simulada)
    theta_sim = sum(lattice) / L
    occupancies.append(theta_sim)
    
    # Calcular la isoterma teórica: theta = 1/(1 + exp(-beta * mu))
    theta_t = 1.0 / (1.0 + math.exp(-beta * mu))
    theta_teorico.append(theta_t)
    
    # Guardar la configuración final para graficarla luego
    lattice_configurations.append(lattice.copy())

# --- Gráfico 1: Ocupación simulada y teórica vs. potencial químico ---
plt.figure(figsize=(6, 4))
plt.plot(mu_values, occupancies, 'o-', label=r'$\theta$ simulada')
plt.plot(mu_values, theta_teorico, 'r--', label=r'$\theta$ teórica')
plt.xlabel(r'Potencial químico $\mu$ (unidades reducidas)')
plt.ylabel(r'Fracción de ocupación $\theta$')
plt.title('Isoterma de Langmuir en 1D')
plt.legend()
plt.grid(True)
plt.show()

# --- Gráfico 2: Mostrar la configuración final 1D para cada valor de μ ---
# Ten en cuenta que, si mu_values tiene muchos puntos, generará varias ventanas de salida.

for i, mu in enumerate(mu_values):
    config_array = np.array(lattice_configurations[i])
    
    # Creamos una imagen 1xL (una sola fila) para visualizar la configuración
    plt.figure(figsize=(8, 1))
    plt.imshow(config_array.reshape(1, L), cmap='Greys', aspect='auto', vmin=0, vmax=1)
    plt.title(f'Configuración 1D para μ = {mu:.2f}')
    plt.colorbar(label='Estado del sitio (0: vacío, 1: ocupado)')
    plt.show()
