# -*- coding: utf-8 -*-
"""
PRÁCTICA 1: Variables continuas. Datos de Stanski/Orlanskii
"""

from modulopractica1 import *
import os

# Variables globales y metadatos -------------------------------
PATH = os.path.dirname(os.path.abspath(__file__)) + os.sep
input_file = PATH + 'orlanskii.csv'

# Si no existe el CSV, lo creamos con los datos de Stanski
if not os.path.exists(input_file):
    datos_stanski = """fcst,obs
5,-1
10,8
9,12
15,13
22,18
13,10
17,16
17,19
19,23
23,24"""
    with open(input_file, 'w') as f:
        f.write(datos_stanski)
    print(f"Creado archivo: {input_file}")

print(f"Archivo de datos: {input_file}")
print("="*50)

# 1. Scatterplot
scatter_plot(input_file)

# 2. Box-plot
box_plot(input_file)

# 3. Scores continuos
score_continuos(input_file)

# 4. Bar plot
bar_plot(input_file)

print("\nPRÁCTICA COMPLETADA.")