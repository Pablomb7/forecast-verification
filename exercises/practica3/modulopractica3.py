
# -*- coding: utf-8 -*-
"""
PRÁCTICA 3: Comparación de 3 estaciones (ECMWF vs SYNOP)
Versión standalone Python 3 - sin src
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from datetime import datetime

# ============================================================
# CLASE Score (idéntica a prácticas anteriores)
# ============================================================
class Score:
    def __init__(self, df):
        self.df = df
        self.fcst = df['fcst'].values
        self.obs = df['obs'].values
        self.error = self.fcst - self.obs

    def get_unconditional_bias(self):
        return np.mean(self.fcst) - np.mean(self.obs)

    def get_bias(self):
        return np.mean(self.fcst - self.obs)

    def get_rmse(self):
        return np.sqrt(np.mean(self.error ** 2))

    def get_mae(self):
        return np.mean(np.abs(self.error))

    def get_nmae(self):
        return np.mean(np.abs(self.error)) / np.mean(self.obs)

    def calcularCorrelacion(self):
        return np.corrcoef(self.fcst, self.obs)[0, 1]


# ============================================================
# CLASE Grafico (ampliada para manejar títulos y bar plots simples)
# ============================================================
class Grafico:
    def __init__(self, df):
        self.df = df
        self.fcst = df['fcst'].values
        self.obs = df['obs'].values
        self.error = self.fcst - self.obs
        if 'date' in df.columns:
            self.date = pd.to_datetime(df['date'])
        else:
            self.date = None

    def scatter(self, title='Scatter Plot'):
        plt.figure(figsize=(6, 6))
        plt.scatter(self.obs, self.fcst, alpha=0.6, edgecolors='k')
        min_val = min(self.obs.min(), self.fcst.min())
        max_val = max(self.obs.max(), self.fcst.max())
        plt.plot([min_val, max_val], [min_val, max_val], 'r--', label='Perfecto')
        plt.xlabel('Observaciones')
        plt.ylabel('Predicciones')
        plt.title(title)
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.show()

    def box_plots(self, title='Box Plots'):
        fig, axes = plt.subplots(1, 2, figsize=(10, 5))
        axes[0].boxplot(self.fcst)
        axes[0].set_title('Predicciones')
        axes[0].set_ylabel('Valor')
        axes[0].grid(alpha=0.3)

        axes[1].boxplot(self.obs)
        axes[1].set_title('Observaciones')
        axes[1].set_ylabel('Valor')
        axes[1].grid(alpha=0.3)

        plt.suptitle(title)
        plt.tight_layout()
        plt.show()

    def bar_plot(self, diccionario, title='Scores'):
        """Acepta un diccionario simple {etiqueta: valor} o una lista de tuplas."""
        if isinstance(diccionario, dict):
            nombres = list(diccionario.keys())
            valores = list(diccionario.values())
        else:  # lista de tuplas
            nombres = [x[0] for x in diccionario]
            valores = [x[1] for x in diccionario]
        plt.figure(figsize=(8, 5))
        colores = ['#3498db', '#2ecc71', '#e74c3c', '#f39c12', '#9b59b6']
        barras = plt.bar(nombres, valores, color=colores[:len(nombres)], edgecolor='black')
        for bar, val in zip(barras, valores):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                     f'{val:.2f}', ha='center', va='bottom', fontweight='bold')
        plt.title(title)
        plt.ylabel('Valor')
        plt.grid(True, alpha=0.3, axis='y')
        plt.tight_layout()
        plt.show()

    def time_serie(self, title='Serie temporal'):
        if self.date is None:
            print("No hay columna 'date'. No se puede hacer time series.")
            return

        df = self.df.copy()
        df['error'] = self.error
        df['error2'] = self.error ** 2

        daily = df.groupby('date').agg(
            bias=('error', 'mean'),
            rmse=('error2', lambda x: np.sqrt(np.mean(x)))
        ).reset_index()

        fig, ax1 = plt.subplots(figsize=(12, 5))

        color1 = 'tab:blue'
        ax1.plot(daily['date'], daily['bias'], color=color1, label='BIAS')
        ax1.set_xlabel('Fecha')
        ax1.set_ylabel('BIAS', color=color1)
        ax1.tick_params(axis='y', labelcolor=color1)
        ax1.grid(alpha=0.3)

        ax2 = ax1.twinx()
        color2 = 'tab:red'
        ax2.plot(daily['date'], daily['rmse'], color=color2, label='RMSE')
        ax2.set_ylabel('RMSE', color=color2)
        ax2.tick_params(axis='y', labelcolor=color2)

        plt.title(title)
        fig.legend(loc='upper left', bbox_to_anchor=(0.1, 0.9))
        fig.tight_layout()
        plt.show()

    def plot_rolling_mean(self, df, score='BIAS', frq=None, title='Media móvil'):
        if frq is None:
            frq = [1, 30, 90]
        if self.date is None:
            print("No hay columna 'date'.")
            return

        df = df.copy()
        df['error'] = self.error
        df['error2'] = self.error ** 2

        if score.upper() == 'BIAS':
            daily = df.groupby('date')['error'].mean().reset_index(name='score')
        elif score.upper() == 'RMSE':
            daily = df.groupby('date')['error2'].apply(lambda x: np.sqrt(np.mean(x))).reset_index(name='score')
        else:
            raise ValueError("score debe ser 'BIAS' o 'RMSE'")

        daily = daily.sort_values('date')

        plt.figure(figsize=(12, 5))
        plt.plot(daily['date'], daily['score'], color='lightgray', alpha=0.7, label='Diario')

        colores = ['blue', 'orange', 'green']
        for i, f in enumerate(frq):
            if f > 1:
                rolling = daily['score'].rolling(window=f, center=True).mean()
                plt.plot(daily['date'], rolling, color=colores[i % len(colores)], linewidth=2,
                         label=f'Media móvil {f} días')

        plt.xlabel('Fecha')
        plt.ylabel(score)
        plt.title(title)
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.show()


# ============================================================
# CLASE StationVerification simulada (datos sintéticos)
# ============================================================
class StationVerification:
    """
    Simula la clase original. Genera datos sintéticos diarios de viento
    para una estación dada, con sesgos y variabilidades diferenciadas.
    """
    def __init__(self, obs_files, grib_files, station, field, ini, end, interval):
        self.station = station
        self.field = field
        self.ini = ini
        self.end = end
        # Generamos datos sintéticos
        self.values = self._generar_datos(station)

    def _generar_datos(self, station):
        np.random.seed(hash(station) % 2**32)  # semilla fija por estación
        fechas = pd.date_range(self.ini, self.end, freq='D')
        n = len(fechas)
        # Base estacional: ciclo anual de viento (más viento en invierno)
        dia_del_año = fechas.dayofyear
        viento_base = 8 + 4 * np.sin(2 * np.pi * (dia_del_año - 80) / 365)  # máximo ~día 80 (marzo)

        # Características específicas de cada estación
        if station == "08221":  # Madrid/Barajas
            sesgo = 1.2
            ruido_obs = 2.0
            ruido_fcst = 2.5
        elif station == "08085":  # Pamplona/Noain
            sesgo = -0.8
            ruido_obs = 2.5
            ruido_fcst = 3.0
        elif station == "08181":  # Barcelona/Aeropuerto
            sesgo = 0.3
            ruido_obs = 1.8
            ruido_fcst = 2.2
        else:
            sesgo, ruido_obs, ruido_fcst = 0.0, 2.0, 2.0

        obs = viento_base + np.random.normal(0, ruido_obs, n)
        fcst = obs + sesgo + np.random.normal(0, ruido_fcst, n)

        df = pd.DataFrame({
            'date': fechas,
            'fcst': fcst,
            'obs': obs
        })
        return df


# ============================================================
# FUNCIONES DE LA PRÁCTICA 3 (adaptadas a listas)
# ============================================================

def scatter_plot(lista):
    for i in lista:
        grf = Grafico(i['df'])
        grf.scatter(title='Estacion {}'.format(i['Station']))

def box_plot(lista):
    for i in lista:
        g1 = Grafico(i['df'])
        g1.box_plots(title='Estacion {}'.format(i['Station']))

def score_continuo(lista):
    """Genera un bar plot con el bias de cada estación."""
    list_bias = []
    for i in lista:
        score = Score(i['df'])
        list_bias.append((i['Station'], score.get_bias()))
    grf = Grafico(lista[0]['df'])  # df cualquiera, solo para instanciar
    grf.bar_plot(dict(list_bias), title='Bias por estación')

def time_serie(lista, score='BIAS', title=None):
    """Muestra la serie temporal de BIAS y RMSE para cada estación."""
    for i in lista:
        g1 = Grafico(i['df'])
        g1.time_serie(title='Estacion {}'.format(i['Station']))

def rolling_mean(lista, score='BIAS', frq=None, title=None):
    """Media móvil para cada estación."""
    for i in lista:
        g1 = Grafico(i['df'])
        g1.plot_rolling_mean(i['df'], score=score, frq=frq,
                             title='Estacion {}'.format(i['Station']))