# -*- coding: utf-8 -*-
"""
PRÁCTICA 7: Verificación categórica binaria con datos horarios.
Comparación para dos umbrales de viento: 5 m/s y 10 m/s.
"""

import datetime as dt
from modulopractica7 import *
import numpy as np
import pandas as pd

def main():
    print("=== PRÁCTICA 7: VERIFICACIÓN CATEGÓRICA HORARIA ===\n")

    # ---------------------------------------------------------
    # Generar datos sintéticos HORARIOS de viento (1 año = 8760 h)
    # ---------------------------------------------------------
    print("Generando datos horarios sintéticos...")
    fechas = pd.date_range('2013-01-01 12:00', '2013-12-31 23:00', freq='1H')
    n = len(fechas)
    np.random.seed(42)

    # Ciclo diurno + estacional
    hora = fechas.hour
    dia = fechas.dayofyear
    # Viento base con máximo por la tarde y en primavera
    viento_base = (6.0
                   + 2.0 * np.sin(2 * np.pi * (hora - 14) / 24)    # máximo ~14 h
                   + 3.0 * np.sin(2 * np.pi * (dia - 80) / 365))    # máximo ~día 80

    obs = viento_base + np.random.normal(0, 1.8, n)
    fcst = obs + 0.8 + np.random.normal(0, 2.2, n)  # sesgo + ruido

    df = pd.DataFrame({'date': fechas, 'Observations': obs, 'Forecasts': fcst})
    print(f"Datos generados: {len(df)} registros horarios.\n")

    # Crear objeto DataSet
    ds = DataSet(df)

    # ---------------------------------------------------------
    # PRIMER UMBRAL: 5 m/s
    # ---------------------------------------------------------
    umbral1 = 5.0
    print("="*60)
    print(f"  ANÁLISIS PARA UMBRAL = {umbral1} m/s")
    print("="*60)

    print(f"\numbral : .......................{umbral1:5.2f}")
    MostrarScatterPlot(ds, umbral1)

    MostrarBoxPlot(ds, "Viento horario - Año 2013")

    umbralExp1 = ">{0}".format(umbral1)
    MostrarScoresCategoricos(ds, umbralExp1, "Viento")

    DibujarCurvaROC(ds, umbralExp1)

    # ---------------------------------------------------------
    # SEGUNDO UMBRAL: 10 m/s
    # ---------------------------------------------------------
    umbral2 = 10.0
    print("\n" + "="*60)
    print(f"  ANÁLISIS PARA UMBRAL = {umbral2} m/s")
    print("="*60)

    print(f"\numbral : .......................{umbral2:5.2f}")
    MostrarScatterPlot(ds, umbral2)

    MostrarBoxPlot(ds, "Viento horario - Año 2013")

    umbralExp2 = ">{0}".format(umbral2)
    MostrarScoresCategoricos(ds, umbralExp2, "Viento")

    DibujarCurvaROC(ds, umbralExp2)

    print("\nPráctica 7 completada.")


if __name__ == "__main__":
    main()