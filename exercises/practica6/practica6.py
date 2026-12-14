# -*- coding: utf-8 -*-
"""
PRÁCTICA 6: Verificación categórica binaria y curva ROC
"""

import datetime as dt
from modulopractica6 import *
import numpy as np
import pandas as pd

def main():
    print("=== PRÁCTICA 6: VERIFICACIÓN CATEGÓRICA BINARIA ===\n")

    # ---------------------------------------------------------
    # Generar datos sintéticos de viento diario con señal
    # ---------------------------------------------------------
    fechas = pd.date_range('2013-01-01', '2013-12-31', freq='D')
    n = len(fechas)
    np.random.seed(42)
    # Observaciones: viento base + ciclo estacional + ruido
    dia = fechas.dayofyear
    obs = 8 + 4 * np.sin(2 * np.pi * (dia - 80) / 365) + np.random.normal(0, 2, n)
    # Modelo: observación + sesgo + ruido (para que haya algo de skill)
    fcst = obs + 1.0 + np.random.normal(0, 2.5, n)
    df = pd.DataFrame({'date': fechas, 'Observations': obs, 'Forecasts': fcst})

    # Crear objeto DataSet
    ds = DataSet(df)

    # ---------------------------------------------------------
    # apt.3: Scatter plot con umbral
    # ---------------------------------------------------------
    UMBRAL = 5.0
    print(f"--- Scatter plot con umbral = {UMBRAL} ---")
    MostrarScatterPlot(ds, UMBRAL)

    # ---------------------------------------------------------
    # apt.4: Box plot
    # ---------------------------------------------------------
    print("--- Box plot ---")
    MostrarBoxPlot(ds, titulo="Viento a 10m (sintético)")

    # ---------------------------------------------------------
    # apt.5: Scores categóricos (evento: viento > 5 m/s)
    # ---------------------------------------------------------
    umbralExp = ">{0}".format(UMBRAL)
    print("\n--- Scores categóricos para viento > 5 m/s ---")
    MostrarScoresCategoricos(ds, umbralExp, variable="Viento")

    # ---------------------------------------------------------
    # apt.6: Curva ROC
    # ---------------------------------------------------------
    print("--- Curva ROC ---")
    DibujarCurvaROC(ds, umbralExp)

    print("\nPráctica 6 completada.")

if __name__ == "__main__":
    main()