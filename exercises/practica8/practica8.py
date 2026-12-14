
# -*- coding: utf-8 -*-
"""
PRÁCTICA 8: Comparación de scores categóricos entre estaciones.
Umbral fijo de viento > 5 m/s para Barcelona, Madrid y Pamplona.
"""

import datetime as dt
from modulopractica8 import *

def main():
    print("=== PRÁCTICA 8: COMPARACIÓN DE ESTACIONES (UMBRAL > 5 m/s) ===\n")

    PATH_OBS = './'
    PATH_FCST = './'

    OBS_FILE = [PATH_OBS + "datos_t_vv_2013.txt"]
    GRIB_FILE = [PATH_FCST + "ecmwfdata201301.grib"]

    UMBRAL = 5.0
    VARIABLE = "VV10m"
    INICIO = dt.datetime(2013, 1, 1, 12, 0)
    FINAL = dt.datetime(2013, 12, 31, 23, 0)
    INTERVAL = 24

    estaciones = {
        "08181": "BARCELONA/AEROPUERTO",
        "08221": "MADRID/BARAJAS",
        "08085": "PAMPLONA/NOAIN"
    }

    umbralExp = ">{0}".format(UMBRAL)

    for codigo, nombre in estaciones.items():
        print("\n" + "="*60)
        print(f"  ESTACIÓN: {nombre} ({codigo})")
        print("="*60)

        # Cargar datos simulados específicos para esta estación
        stVerif = StationVerification(OBS_FILE, GRIB_FILE, codigo, VARIABLE,
                                      INICIO, FINAL, INTERVAL)
        df = stVerif.values
        ds = DataSet(df)

        # Mostrar scatter plot con umbral
        MostrarScatterPlot(ds, umbral=UMBRAL,
                           titulo=f'{nombre} - Scatter (umbral={UMBRAL} m/s)')

        # Mostrar box plot
        MostrarBoxPlot(ds, titulo=f'{nombre} - Viento a 10m')

        # Scores categóricos
        MostrarScoresCategoricos(ds, umbralExp, variable="Viento")

        # Curva ROC
        DibujarCurvaROC(ds, umbralExp, titulo=f'ROC - {nombre}')

    print("\n" + "="*60)
    print("  COMPARATIVA FINAL DE SCORES")
    print("="*60)

    # Tabla comparativa
    print("\n{:25s} {:>8s} {:>8s} {:>8s} {:>8s} {:>8s}".format(
        "Estación", "TPR", "FPR", "CSI", "TSS", "FBI"))
    print("-"*65)

    for codigo, nombre in estaciones.items():
        stVerif = StationVerification(OBS_FILE, GRIB_FILE, codigo, VARIABLE,
                                      INICIO, FINAL, INTERVAL)
        ds = DataSet(stVerif.values)
        cb = CategoricosBinarios(ds.df, umbralExp)
        tpr = cb.calculate_hit_rate()
        fpr = cb.calculate_far()
        csi = cb.critical_success_index()
        tss = cb.calculate_tss()
        fbi = cb.calculate_fbi()
        print("{:25s} {:8.3f} {:8.3f} {:8.3f} {:8.3f} {:8.2f}".format(
            nombre, tpr, fpr, csi, tss, fbi))

    print("\nPráctica 8 completada.")


if __name__ == "__main__":
    main()