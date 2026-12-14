
# -*- coding: utf-8 -*-
"""
PRÁCTICA 5: Comparación modelo ECMWF vs persistencia
"""

import datetime as dt
from modulopractica5 import *

# Configuración (no se usan archivos reales, todo simulado)
PATH_OBS = './'
PATH_FCST = './'
OBS_FILE = [PATH_OBS + "datos_t_vv_2013.txt"]
GRIB_FILE = [PATH_FCST + "ecmwfdata201301.grib"]

STATION = "08085"        # Pamplona/Noain
FIELD = "VV10m"
INI = dt.datetime(2013, 1, 1, 12)
END = dt.datetime(2013, 12, 31, 23)
INTERVAL = 24
DAYS_PERSISTENCE = 1

# Cargar datos (simulados) y calcular persistencia
o = StationVerification(OBS_FILE, GRIB_FILE, STATION, FIELD, INI, END, INTERVAL)
df = o.calculate_persistence(DAYS_PERSISTENCE)

print("Columnas del DataFrame:", df.columns.tolist())
print("Primeras filas:")
print(df.head())

# ------------------------------------------------------------------
# Análisis para el MODELO (columna 'fcst' vs 'obs')
# ------------------------------------------------------------------
print("\n======= ANÁLISIS DEL MODELO ECMWF =======")
# 1. Scatter plot
scatter_plot(df)

# 2. Box plots
box_plot(df)

# 3. Scores continuos
score_continuos(df)
bar_plot(df)

# 4. Serie temporal de bias y rmse
time_serie(df)

# 5. Media móvil
media_movil(df, score='BIAS', frq=[1, 30, 90], title='Media móvil BIAS - Modelo ECMWF')
media_movil(df, score='RMSE', frq=[1, 30, 90], title='Media móvil RMSE - Modelo ECMWF')


# ------------------------------------------------------------------
# Análisis para la PERSISTENCIA (columna 'persistence' vs 'obs')
# ------------------------------------------------------------------
print("\n======= ANÁLISIS DE LA PERSISTENCIA =======")
# Crear un DataFrame con fcst = persistence
df_pers = df[['date', 'obs']].copy()
df_pers['fcst'] = df['persistence']

# 1. Scatter plot
g = Grafico(df_pers)
g.scatter(title='Persistencia (t-1) vs Observaciones')

# 2. Box plots
g.box_plots(title='Persistencia vs Observaciones')

# 3. Scores
s = Score(df_pers)
print("\n ==== SCORES CONTINUOS (Persistencia) =======\n")
print(f" unconditional bias: {s.get_unconditional_bias():5.2f}")
print(f" bias              : {s.get_bias():5.2f}")
print(f" rmse              : {s.get_rmse():5.2f}")
print(f" mae               : {s.get_mae():5.2f}")
print(f" nmae              : {s.get_nmae():5.2f}")
print(f" correlación       : {s.calcularCorrelacion():5.2f}")

g.bar_plot({
    'UnBIAS': s.get_unconditional_bias(),
    'BIAS': s.get_bias(),
    'RMSE': s.get_rmse(),
    'MAE': s.get_mae(),
    'NMAE': s.get_nmae()
}, title='Scores de la Persistencia')

# 4. Serie temporal
g.time_serie(title='Serie temporal de BIAS y RMSE (Persistencia)')

# 5. Media móvil
media_movil(df_pers, score='BIAS', frq=[1, 30, 90], title='Media móvil BIAS - Persistencia')
media_movil(df_pers, score='RMSE', frq=[1, 30, 90], title='Media móvil RMSE - Persistencia')

print("\nPráctica 5 completada.")