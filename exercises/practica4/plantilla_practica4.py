# -*- coding: utf-8 -*-
"""
PRÁCTICA 4: Verificación completa con datos sintéticos
"""

from modulopractica4 import *

def main():
    print("=== PRÁCTICA 4: VERIFICACIÓN CON DATOS SINTÉTICOS ===\n")

    # 1. Crear datos de ejemplo (diarios con media 15 y sigma 3, simulando temperatura)
    print("Creando datos sintéticos diarios (media 15, sigma 3)...")
    df_diario = CrearDatos(tipo="Diario", xmedia=15.0, xsigma=3.0)
    # Envolver en un DataSet simulado
    ds = DataSet(df_diario)

    # 2. Scatter plot
    print("\n--- 1. Diagrama de dispersión ---")
    MostrarScatterPlot(ds, variable="Temperatura")

    # 3. Box plot
    print("\n--- 2. Box plots ---")
    MostrarBoxPlot(ds, titulo="Temperatura diaria")

    # 4. Scores continuos
    print("\n--- 3. Scores continuos ---")
    MostrarScores(ds, titulo="Temperatura")

    # 5. Serie temporal
    print("\n--- 4. Serie temporal ---")
    DibujarSerieTemporal(ds, titulo="Temperatura diaria - Año 2014")

    # 6. Medias móviles
    print("\n--- 5. Medias móviles (ventana 30 días) ---")
    MostrarMediasMoviles(ds, nsamples=30, freqSt='1D', variable='Temperatura')

    print("\nPráctica 4 completada.")

if __name__ == "__main__":
    main()