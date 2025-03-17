#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Mar 16 15:56:34 2025

@author: aalbesa
"""
 
import numpy as np

# Numero de puntos a simular
N = 10000000

# Generacion de puntos aleatorios en un cuadrado
puntos = np.random.uniform(-1, 1, (N, 2))

# Contar puntos dentro del circulo
dentro_circulo = np.sum(np.sum(puntos**2, axis=1) <= 1)

# Estimacion del valor de pi
pi_estimado = (dentro_circulo / N) * 4

print(f"Estimacion de pi: {pi_estimado}")