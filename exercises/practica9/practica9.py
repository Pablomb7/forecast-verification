# -*- coding: utf-8 -*-
"""
PRÁCTICA 9: Verificación de precipitación. Comparación de umbrales.
"""

import pandas as pd
import numpy as np
from modulopractica9 import *

def main():
    print("=== PRÁCTICA 9: VERIFICACIÓN DE PRECIPITACIÓN ===\n")

    # Configuración
    PATH_OBS = './'
    ESTACION = '08002'   # La Coruña (también: 08181, 08085, 08221)
    MOD = 'ifs'           # Modelo
    VARIABLE = "PCP"

    # Cargar datos
    file_name = PATH_OBS + 'verif_' + ESTACION + '_' + MOD + '.csv'
    df = StationVerification.from_csv(file_name, ESTACION, MOD, VARIABLE)

    # Eliminar NaN
    df = df[np.isfinite(df['Forecasts'])]
    print(f"Datos cargados: {len(df)} registros")
    print(f"Precipitación media obs: {df['Observations'].mean():.2f} mm")
    print(f"Precipitación media fcst: {df['Forecasts'].mean():.2f} mm")
    print(f"Días con lluvia (>0.1 mm): {np.sum(df['Observations'] > 0.1)}")

    # ================================================
    # VERIFICACIÓN CONTINUA
    # ================================================
    print("\n" + "="*60)
    print("  VERIFICACIÓN CONTINUA")
    print("="*60)
    score_continuos(df)
    bar_plot(df)
    time_serie(df)
    media_movil(df, score='BIAS', frq=[1, 30, 90],
                title='Media móvil BIAS - Precipitación')
    media_movil(df, score='RMSE', frq=[1, 30, 90],
                title='Media móvil RMSE - Precipitación')

    # ================================================
    # VERIFICACIÓN CATEGÓRICA (umbral 0.1 mm)
    # ================================================
    print("\n" + "="*60)
    print("  VERIFICACIÓN CATEGÓRICA (Umbral > 0.1 mm)")
    print("="*60)
    ds = DataSet(df)
    UMBRAL = 0.1
    umbralExp = ">{0}".format(UMBRAL)
    MostrarScoresCategoricos(ds, umbralExp, "PCP")
    MostrarScatterPlot(ds, UMBRAL)
    MostrarBoxPlot(ds, "Precipitación")

    # ================================================
    # COMPARACIÓN DE UMBRALES
    # ================================================
    print("\n" + "="*60)
    print("  COMPARACIÓN DE MÚLTIPLES UMBRALES")
    print("="*60)
    umbrales = [0.1, 0.3, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 30.0]
    print("\n UMB   PC     FPR    CSI    Odds   POFD   B.C.   TPR    TSS    FBI")
    print("-"*70)
    for umb in umbrales:
        print(f"{umb:5.1f} ", end="")
        umbralExp = ">{0}".format(umb)
        MostrarScoresCategoricos2(ds, umbralExp)

    # ================================================
    # EXTRA: ANÁLISIS POR ESTACIÓN DEL AÑO
    # ================================================
    print("\n" + "="*60)
    print("  EXTRA: ANÁLISIS POR ESTACIÓN DEL AÑO")
    print("="*60)

    df_est = df.copy()
    df_est['DATE'] = pd.to_datetime(df_est['DATE'])
    df_est.set_index('DATE', inplace=True)

    # Invierno (DJF)
    df_inv = df_est[(df_est.index.month == 12) |
                     (df_est.index.month <= 2)].reset_index()
    print(f"\n--- INVIERNO ({len(df_inv)} días) ---")
    score_continuos(df_inv)

    # Verano (JJA)
    df_ver = df_est[(df_est.index.month >= 6) &
                     (df_est.index.month <= 8)].reset_index()
    print(f"\n--- VERANO ({len(df_ver)} días) ---")
    score_continuos(df_ver)

    print("\nPráctica 9 completada.")


if __name__ == "__main__":
    main()