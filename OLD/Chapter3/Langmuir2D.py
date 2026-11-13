import numpy as np
import random
import math
import matplotlib.pyplot as plt

# Parámetros del modelo en 2D
L = 50           # La red tendrá LxL sitios
T = 1.0          # Temperatura (unidades reducidas)
beta = 1.0 / T   # Factor beta

# Rango de potencial químico a explorar (unidades reducidas)
mu_values = np.linspace(-5, 5, 10)  # Usamos 10 valores para evitar demasiadas figuras

# Número de pasos Monte Carlo para cada valor de μ
MC_steps = 15000

# Listas para almacenar resultados
occupancies = []            # Fracción de sitios ocupados simulada para cada μ
theta_teorico = []          # Fracción de sitios ocupados teórica para cada μ
lattice_configurations = [] # Configuración final de la red para cada μ

# Simulación para cada valor de μ
for mu in mu_values:
    # Inicialización: configuración aleatoria de la red 2D (0: vacío, 1: ocupado)
    lattice = np.random.choice([0, 1], size=(L, L))
    
    # Realización de MC_steps pasos de Monte Carlo
    for step in range(MC_steps):
        # Elegir aleatoriamente un sitio (i, j)
        i = random.randint(0, L - 1)
        j = random.randint(0, L - 1)
        state = lattice[i, j]
        
        if state == 0:
            # Intento de ocupación: 0 -> 1, ΔE = -μ
            dE = -mu
            # Se acepta el movimiento con probabilidad min(1, exp(βμ))
            if dE < 0 or random.random() < math.exp(-beta * dE):
                lattice[i, j] = 1
        else:
            # Intento de vaciado: 1 -> 0, ΔE = μ
            dE = mu
            # Se acepta el movimiento con probabilidad min(1, exp(-βμ))
            if dE < 0 or random.random() < math.exp(-beta * dE):
                lattice[i, j] = 0

    # Calcular la fracción de sitios ocupados simulada
    theta_sim = np.sum(lattice) / (L * L)
    occupancies.append(theta_sim)
    
    # Calcular la isoterma teórica: theta = 1/(1 + exp(-beta * mu))
    theta_t = 1.0 / (1.0 + math.exp(-beta * mu))
    theta_teorico.append(theta_t)
    
    # Guardar la configuración final para graficarla
    lattice_configurations.append(lattice.copy())

# Gráfico 1: Fracción de ocupación simulada y teórica vs. potencial químico
plt.figure(figsize=(6, 4))
plt.plot(mu_values, occupancies, 'o-', label=r'$\theta$ simulada')
plt.plot(mu_values, theta_teorico, 'r--', label=r'$\theta$ teórica')
plt.xlabel(r'Potencial químico $\mu$ (unidades reducidas)')
plt.ylabel(r'Fracción de ocupación $\theta$')
plt.title('Isoterma de Langmuir en 2D')
plt.legend()
plt.grid(True)
plt.show()

# Gráfico 2: Mostrar la configuración final de la red 2D para cada valor de μ
for i, mu in enumerate(mu_values):
    plt.figure(figsize=(5, 5))
    plt.imshow(lattice_configurations[i], cmap='Greys', interpolation='none', vmin=0, vmax=1)
    plt.title(f'Configuración 2D para μ = {mu:.2f}')
    plt.colorbar(label='Estado del sitio (0: vacío, 1: ocupado)')
    plt.show()
