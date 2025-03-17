import math
import random

# Parámetros de la celda y condiciones físicas (en unidades SI)
V_celda = 4.09e-23         # Volumen de la celda (m^3)
P = 101325                 # Presión en Pascales (1 atm)
T = 300                    # Temperatura en Kelvin
R = 8.314                  # Constante de los gases, J/(mol·K)
Na = 6.022e23              # Número de Avogadro

# Se calcula la cantidad ideal de partículas según la ley de los gases ideales:
n_moles = (P * V_celda) / (R * T)
N_ideal = n_moles * Na

# En este caso, la actividad se define como el número ideal de partículas.
activity = N_ideal

# Parámetros para las subrutinas de energía (se mantienen para preservar la estructura)
sigma = 1.0   # Valor característico (no influye en gas ideal)
rcut = 2.5    # Distancia de corte (no se usa en este caso)

# Listas que representan el sistema
atoms = []   # Lista de posiciones: cada átomo es una tupla (x, y, z)
locate = []  # Lista de índices activos

def anint(x):
    """Redondea al entero más cercano, emulando ANINT de Fortran."""
    return round(x)

def add_atom(rx, ry, rz):
    """Agrega un átomo a la lista y actualiza la lista de índices activos."""
    global atoms, locate
    atoms.append((rx, ry, rz))
    locate.append(len(atoms) - 1)

def remove_atom(nloc):
    """Elimina el átomo en la posición nloc de 'locate' y reconstruye la lista de índices."""
    global atoms, locate
    index_to_remove = locate[nloc]
    del atoms[index_to_remove]
    locate = list(range(len(atoms)))

def potin(rxi, ryi, rzi, N, sigma, rcut, rmin):
    """
    Calcula el cambio en energía potencial (DELTV) y virial (DELTW) para la adición.
    En un gas ideal asignamos ambos cambios igual a 1 y ovrlap=False.
    """
    DELTV = 0
    DELTW = 1.0
    ovrlap = False
    return DELTV, DELTW, ovrlap

def potout(ipull, N, sigma, rcut):
    """
    Calcula el cambio en energía potencial (DELTV) y virial (DELTW) para la eliminación.
    En un gas ideal se asigna 1 a ambos.
    """
    DELTV = 0
    DELTW = 1.0
    return DELTV, DELTW

def trial_create(temp, Z, sigma, rcut, V, W):
    """
    Intenta la creación de un átomo.
    Se genera una posición aleatoria dentro de la celda, se calcula el cambio de energía
    (aquí DELTV=1) y se evalúa el criterio:
      DELTCB = beta*(E_nuevo - E_viejo) - ln(Z/(N+1))
    donde E_nuevo = V + DELTV y E_viejo = V.
    """
    global atoms, locate

    create = False
    beta = 1.0 / temp
    rmin = 0.5 * sigma
    N = len(atoms)
    Ntrial = N + 1

    if Ntrial >= 50000:
        raise Exception("Se alcanzó el número máximo de átomos en la celda.")

    # Generar posición aleatoria en una celda cúbica de volumen V_celda
    lado = V_celda ** (1.0 / 3.0)
    rx_new = random.random() * lado - 0.5 * lado
    ry_new = random.random() * lado - 0.5 * lado
    rz_new = random.random() * lado - 0.5 * lado

    DELTV, DELTW, ovrlap = potin(rx_new, ry_new, rz_new, N, sigma, rcut, rmin)

    if not ovrlap:
        # Se define explícitamente la energía vieja y la nueva
        E_old = V
        E_new = V + DELTV
        DELTCB = beta * (E_new - E_old) - math.log(Z / float(Ntrial))
        if DELTCB < 75.0:
            if DELTCB <= 0.0 or math.exp(-DELTCB) > random.random():
                create = True
                add_atom(rx_new, ry_new, rz_new)
                V += DELTV
                W += DELTW
                N = Ntrial

    return N, V, W, create

def trial_destroy(temp, Z, sigma, rcut, V, W):
    """
    Intenta la destrucción de un átomo.
    Se selecciona un átomo aleatorio y se calcula el cambio en energía (DELTV=1 para gas ideal).
    El criterio de aceptación se calcula como:
      DELTDB = beta*(E_nuevo - E_viejo) - ln(N/Z)
    donde E_nuevo = V + DELTV y E_viejo = V.
    """
    global atoms, locate

    ghost = False
    beta = 1.0 / temp
    N = len(atoms)
    if N <= 1:
        return N, V, W, ghost

    nloc = int(random.random() * N)
    ipull = locate[nloc]

    DELTV, DELTW = potout(ipull, N, sigma, rcut)
    E_old = V
    E_new = V + DELTV
    DELTDB = beta * (E_new - E_old) - math.log(float(N) / Z)

    if DELTDB < 75.0:
        if DELTDB < 0.0 or math.exp(-DELTDB) > random.random():
            ghost = True
            remove_atom(nloc)
            V += DELTV
            W += DELTW
            N = N - 1

    return N, V, W, ghost

if __name__ == "__main__":
    # Condiciones de la simulación dimensional
    temp = T    # Temperatura en Kelvin
    V_energia = 0.0   # Energía potencial acumulada
    W_virial = 0.0    # Virial acumulado

    print("Volumen de la celda = {:.3e} m^3".format(V_celda))
    print("Número ideal de partículas (según la ley de los gases ideales) = {:.2f}".format(N_ideal))
    print("Actividad (Z) = {:.2f}".format(activity))
    print("--------------------------------------------------")

    # Inicialmente se colocan algunos átomos (por ejemplo, la mitad del número ideal)
    atoms = []
    locate = []
    N_inicial = int(N_ideal * 2)
    lado = V_celda ** (1.0 / 3.0)
    for _ in range(N_inicial):
        rx = random.random() * lado - 0.5 * lado
        ry = random.random() * lado - 0.5 * lado
        rz = random.random() * lado - 0.5 * lado
        add_atom(rx, ry, rz)

    print("Número inicial de átomos:", len(atoms))

    # Realizamos muchos pasos de Monte Carlo en el ensamble gran canónico
    pasos = 10000
    historial_N = []  # Para registrar el número de partículas en cada paso

    for paso in range(pasos):
        if random.random() < 0.5:
            N, V_energia, W_virial, creado = trial_create(temp, activity, sigma, rcut, V_energia, W_virial)
        else:
            N, V_energia, W_virial, eliminado = trial_destroy(temp, activity, sigma, rcut, V_energia, W_virial)
        historial_N.append(len(atoms))

    # Estadísticas finales
    N_final = len(atoms)
    promedio = sum(historial_N) / len(historial_N)
    print("--------------------------------------------------")
    print("Después de {} pasos:".format(pasos))
    print("Número final de átomos =", N_final)
    print("Número promedio de átomos =", promedio)
    print("Número ideal (teórico) =", N_ideal)
