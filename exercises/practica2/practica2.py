
# -*- coding: utf-8 -*-
"""
PRÁCTICA 2: ECMWF vs SYNOP - Verificación horaria/diaria
"""

import datetime as dt
from modulopractica2 import *

# Configuración (simplificada, no se usan GRIB reales)
PATH_OBS = './'
PATH_FCST = './'   # no se usa realmente

OBS_FILE = [PATH_OBS + "datos_t_vv_2013.txt"]   # no se usa, solo para compatibilidad
GRIB_FILE = [PATH_FCST + "ecmwfdata201301.grib"] # idem

STATION = "08085"
FIELD = "VV10m"
INI = dt.datetime(2013, 1, 1, 12)
END = dt.datetime(2013, 12, 31, 23)
INTERVAL = 24

# Carga de datos (desde CSV propio, o genera ejemplo)
o = StationVerification(OBS_FILE, GRIB_FILE, STATION, FIELD, INI, END, INTERVAL)
df_diario = o.values

# 1. Scatterplot
scatter_plot(df_diario)

# 2. Box-plot
box_plot(df_diario)

# 3. Scores básicos
score_continuos(df_diario)
bar_plot(df_diario)

# 4. Serie temporal de BIAS y RMSE
time_serie(df_diario)

# 5. Media móvil (diaria, mensual, trimestral)
media_movil(df_diario, score='BIAS', frq=[1, 30, 90],
            title='Media móvil del BIAS - ECMWF vs SYNOP',
            ylabel='BIAS')
media_movil(df_diario, score='RMSE', frq=[1, 30, 90],
            title='Media móvil del RMSE - ECMWF vs SYNOP',
            ylabel='RMSE')