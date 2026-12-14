
# -*- coding: utf-8 -*-
"""
PRÁCTICA 3: Comparación de verificaciones de 3 estaciones.
"""

import datetime as dt
from modulopractica3 import *

# Configuración (no se usan archivos reales)
PATH_OBS = './'
PATH_FCST = './'

OBS_FILE = [PATH_OBS + "datos_t_vv_2013.txt"]
GRIB_FILE = [PATH_FCST + "ecmwfdata201301.grib"]  # solo referencia

STATION_NAME = ['Madrid/Barajas', 'Pamplona/Noain', 'Barcelona/Aeropuerto']
STATIONS = ["08221", "08085", "08181"]
FIELD = "VV10m"
INI = dt.datetime(2013, 1, 1, 12)
END = dt.datetime(2013, 12, 31, 23)
INTERVAL = 24

# Cargar datos simulados en una lista de diccionarios
lista = []
for name, station in zip(STATION_NAME, STATIONS):
    o = StationVerification(OBS_FILE, GRIB_FILE, station, FIELD, INI, END, INTERVAL)
    lista.append({'Station': name, 'df': o.values})
    print(f"{name}: {len(o.values)} registros cargados.")

# 1. Scatter plot de cada estación
scatter_plot(lista)

# 2. Box plots (opcional, descomentar si se quiere)
# box_plot(lista)

# 3. Bar plot del bias de cada estación
score_continuo(lista)

# 4. Series temporales del bias y RMSE para cada estación
time_serie(lista)

# 5. Media móvil del bias (1, 30, 90 días) para cada estación
rolling_mean(lista, score='BIAS', frq=[1, 30, 90])