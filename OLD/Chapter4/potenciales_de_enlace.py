# potenciales_de_enlace.py

import numpy as np

def energia_enlace_armonico(k_b, b_actual, b_0):
    """
    Calcula la energía de un enlace utilizando un potencial armónico.
    
    Args:
        k_b (float): Constante de fuerza del enlace (ej. kcal/mol/Å^2).
        b_actual (float): Longitud actual del enlace (ej. Å).
        b_0 (float): Longitud de equilibrio del enlace (ej. Å).
        
    Returns:
        float: Energía del enlace en las unidades consistentes con k_b.
    """
    return 0.5 * k_b * (b_actual - b_0)**2

def energia_enlace_morse(de, a, b_actual, b_0):
    """
    Calcula la energía de un enlace utilizando un potencial de Morse.
    
    Args:
        de (float): Energía de disociación del enlace (ej. kcal/mol).
        a (float): Constante de ajuste de la forma del potencial (ej. Å^-1).
        b_actual (float): Longitud actual del enlace (ej. Å).
        b_0 (float): Longitud de equilibrio del enlace (ej. Å).
        
    Returns:
        float: Energía del enlace en las unidades consistentes con de.
    """
    return de * (1 - np.exp(-a * (b_actual - b_0)))**2

# --- Ejemplo de uso ---
if __name__ == '__main__':
    # Ejemplo de uso de potencial armónico
    k_b_ejemplo = 2000.0  # kcal/mol/Å^2
    b_actual_ejemplo = 1.55 # Å
    b_0_ejemplo = 1.50      # Å
    energia_armonica = energia_enlace_armonico(k_b_ejemplo, b_actual_ejemplo, b_0_ejemplo)
    print(f"Energía de enlace armónico: {energia_armonica:.2f} kcal/mol")

    # Ejemplo de uso de potencial de Morse (valores ilustrativos)
    de_ejemplo = 100.0  # kcal/mol
    a_ejemplo = 2.0     # Å^-1
    b_actual_ejemplo_morse = 2.0 # Å
    b_0_ejemplo_morse = 1.5      # Å
    energia_morse = energia_enlace_morse(de_ejemplo, a_ejemplo, b_actual_ejemplo_morse, b_0_ejemplo_morse)
    print(f"Energía de enlace Morse: {energia_morse:.2f} kcal/mol")
