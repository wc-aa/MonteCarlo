# potencial_lennard_jones.py

import numpy as np

def energia_lennard_jones(r, epsilon, sigma):
    """
    Calcula la energía de Lennard-Jones entre dos partículas.
    
    Args:
        r (float): Distancia entre las partículas.
        epsilon (float): Profundidad del pozo de potencial.
        sigma (float): Distancia a la que la energía es cero.
        
    Returns:
        float: Energía de Lennard-Jones.
    """
    if r <= 1e-10: # Evitar división por cero o distancias extremadamente pequeñas
        return float('inf')  
    term_12 = (sigma / r)**12
    term_6 = (sigma / r)**6
    return 4 * epsilon * (term_12 - term_6)

# Función para aplicar reglas de combinación de Lorentz-Berthelot
def combinar_lj_parametros(epsilon_i, sigma_i, epsilon_j, sigma_j):
    """
    Aplica las reglas de combinación de Lorentz-Berthelot para parámetros LJ.
    
    Args:
        epsilon_i (float): Epsilon del átomo i.
        sigma_i (float): Sigma del átomo i.
        epsilon_j (float): Epsilon del átomo j.
        sigma_j (float): Sigma del átomo j.
        
    Returns:
        tuple: (epsilon_ij, sigma_ij) combinados.
    """
    sigma_ij = (sigma_i + sigma_j) / 2.0
    epsilon_ij = np.sqrt(epsilon_i * epsilon_j)
    return epsilon_ij, sigma_ij

# --- Ejemplo de uso ---
if __name__ == '__main__':
    r_ejemplo = 3.5  # en Å
    epsilon_i_ejemplo = 0.1  # en kcal/mol
    sigma_i_ejemplo = 3.0    # en Å
    epsilon_j_ejemplo = 0.08 # en kcal/mol
    sigma_j_ejemplo = 2.8    # en Å

    # Combinar parámetros para un par heterogéneo
    epsilon_ij, sigma_ij = combinar_lj_parametros(epsilon_i_ejemplo, sigma_i_ejemplo, 
                                                  epsilon_j_ejemplo, sigma_j_ejemplo)

    energia = energia_lennard_jones(r_ejemplo, epsilon_ij, sigma_ij)
    print(f"Parámetros combinados: epsilon_ij={epsilon_ij:.4f}, sigma_ij={sigma_ij:.4f}")
    print(f"Energía de Lennard-Jones (combinada): {energia:.4f} kcal/mol")
