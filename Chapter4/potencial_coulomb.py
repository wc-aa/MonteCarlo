# potencial_coulomb.py

def energia_coulomb(q_a, q_b, r, epsilon_r=1.0):
    """
    Calcula la energía de Coulomb entre dos cargas puntuales.
    
    Args:
        q_a (float): Carga parcial del átomo A (ej. en unidades de carga elemental 'e').
        q_b (float): Carga parcial del átomo B (ej. en unidades de carga elemental 'e').
        r (float): Distancia entre los átomos (ej. Å).
        epsilon_r (float): Permitividad dieléctrica relativa del medio 
               (por defecto 1.0 para el vacío).
               
    Returns:
        float: Energía de Coulomb en kcal/mol.
    """
    # Constante electrostática en (kcal*Å)/(mol*e^2)
    # k = 1 / (4 * pi * epsilon_0) convertido a estas unidades
    k_electrostatic = 332.0716  
    
    if r <= 1e-10: # Evitar división por cero o distancias extremadamente pequeñas
        return float('inf')  
    return k_electrostatic * (q_a * q_b) / (epsilon_r * r)

# --- Ejemplo de uso ---
if __name__ == '__main__':
    q_a_ejemplo = 0.4   # carga elemental
    q_b_ejemplo = -0.8  # carga elemental
    r_ejemplo_coulomb = 4.0 # Å
    epsilon_r_ejemplo = 1.0 # para simulaciones con solvente explícito, a menudo se usa 1.0
    energia = energia_coulomb(q_a_ejemplo, q_b_ejemplo, r_ejemplo_coulomb, epsilon_r_ejemplo)
    print(f"Energía de Coulomb: {energia:.2f} kcal/mol")
