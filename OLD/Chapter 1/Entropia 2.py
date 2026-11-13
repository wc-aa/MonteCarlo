import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import math

# --- Parámetros de la Simulación ---
N_PARTICLES = 100  # Número total de partículas (¡puedes cambiarlo!)
BOX_SIZE = 10      # Tamaño visual de la caja
STEPS = 500        # Número de pasos en la simulación

# --- Constantes Físicas ---
k_B = 1.380649e-23  # Constante de Boltzmann

# --- Preparación de la Simulación ---
# Estado inicial: ¡Todas las partículas a la izquierda! (Estado de baja entropía)
particle_positions = np.zeros(N_PARTICLES, dtype=int)

# Historial para los gráficos
history_n_left = []
history_entropy = []

# --- Funciones Auxiliares ---
def calculate_omega(N, n_L):
    """Calcula el número de microestados (Omega) para un macroestado dado."""
    # math.comb(n, k) calcula "n choose k" de forma eficiente y segura para enteros grandes
    return math.comb(N, n_L)

def calculate_entropy(omega):
    """Calcula la entropía de Boltzmann S = k_B * ln(Omega)."""
    if omega <= 0:  # Omega nunca será 0 con math.comb, pero es buena práctica
        return 0.0 # La entropía de un estado imposible es 0 (o -inf, pero 0 es más práctico)
    
    # ***** CORRECCIÓN CLAVE *****
    # Usar math.log para escalares en lugar de np.log
    return k_B * math.log(omega)

# --- Configuración de la Figura y los Gráficos ---
fig = plt.figure(figsize=(12, 8))
gs = fig.add_gridspec(2, 2) # 2x2 grid

# 1. Caja de simulación
ax_box = fig.add_subplot(gs[:, 0])
ax_box.set_title(f"Simulación de Partículas (N={N_PARTICLES})")
ax_box.set_xticks([])
ax_box.set_yticks([])
ax_box.axvline(BOX_SIZE / 2, color='black', linestyle='--')
particles_scatter = ax_box.scatter([], [], s=50, c=[], cmap='coolwarm', vmin=0, vmax=1)
ax_box.set_xlim(0, BOX_SIZE)
ax_box.set_ylim(0, BOX_SIZE)

# 2. Gráfico de Entropía
ax_entropy = fig.add_subplot(gs[0, 1])
ax_entropy.set_title("Evolución de la Entropía del Sistema")
ax_entropy.set_xlabel("Paso de la simulación")
ax_entropy.set_ylabel("Entropía ($S/k_B$)")
line_entropy, = ax_entropy.plot([], [], 'r-')
max_omega_possible = calculate_omega(N_PARTICLES, N_PARTICLES // 2)
max_entropy_possible = calculate_entropy(max_omega_possible) / k_B
ax_entropy.set_xlim(0, STEPS)
ax_entropy.set_ylim(0, max_entropy_possible * 1.1 if max_entropy_possible > 0 else 1)
ax_entropy.grid(True, linestyle='--', alpha=0.6)

# 3. Gráfico de Macroestado
ax_macro = fig.add_subplot(gs[1, 1])
ax_macro.set_title("Evolución del Macroestado")
ax_macro.set_xlabel("Paso de la simulación")
ax_macro.set_ylabel("Nº Partículas a la Izquierda ($n_L$)")
line_macro, = ax_macro.plot([], [], 'b-')
ax_macro.set_xlim(0, STEPS)
ax_macro.set_ylim(0, N_PARTICLES)
ax_macro.axhline(N_PARTICLES / 2, color='gray', linestyle=':', label='Equilibrio (N/2)')
ax_macro.legend(loc='upper right')
ax_macro.grid(True, linestyle='--', alpha=0.6)

plt.tight_layout()

# --- Función de Animación ---
def update(frame):
    # 1. Mover una partícula aleatoria
    particle_to_move = np.random.randint(0, N_PARTICLES)
    particle_positions[particle_to_move] = 1 - particle_positions[particle_to_move]
    
    # 2. Calcular el macroestado y entropía actuales
    n_left_current = np.sum(particle_positions == 0)
    omega_current = calculate_omega(N_PARTICLES, n_left_current)
    entropy_current = calculate_entropy(omega_current)
    
    # 3. Añadir al historial
    history_n_left.append(n_left_current)
    history_entropy.append(entropy_current / k_B)
    
    # 4. Actualizar visualización de partículas
    x_coords = np.random.rand(N_PARTICLES) * (BOX_SIZE / 2) + particle_positions * (BOX_SIZE / 2)
    y_coords = np.random.rand(N_PARTICLES) * BOX_SIZE
    particles_scatter.set_offsets(np.c_[x_coords, y_coords])
    particles_scatter.set_array(particle_positions)
    
    # 5. Actualizar los gráficos de historial
    steps = np.arange(len(history_n_left))
    line_entropy.set_data(steps, history_entropy)
    line_macro.set_data(steps, history_macro)
    
    return particles_scatter, line_entropy, line_macro

# --- Crear y Ejecutar la Animación ---
# Para evitar errores en algunos sistemas, renombramos una de las variables del historial
history_macro = history_n_left # Usamos un alias para mayor claridad en la función de update

ani = FuncAnimation(fig, update, frames=STEPS, interval=20, blit=True, repeat=False)

# Guardar la animación como un GIF 
# (requiere tener 'pillow' instalado: pip install pillow)
try:
    print("Guardando animación como 'boltzmann_entropy_animation.gif'... Esto puede tardar un momento.")
    ani.save('boltzmann_entropy_animation.gif', writer='pillow', fps=30)
    print("¡Animación guardada con éxito!")
except Exception as e:
    print(f"No se pudo guardar la animación. Error: {e}")
    print("Asegúrate de tener la biblioteca 'pillow' instalada.")

plt.show()