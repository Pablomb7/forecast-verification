
# -*- coding: utf-8 -*-
"""
PRÁCTICA 2: Variables continuas. ECMWF vs SYNOP.
Versión standalone Python 3 - sin dependencia de src
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import datetime, timedelta
import os

# ============================================================
# CLASE Score (igual que práctica 1, sin cambios)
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
# CLASE Grafico (ampliada con time_serie y media móvil)
# ============================================================
class Grafico:
    def __init__(self, df):
        self.df = df
        self.fcst = df['fcst'].values
        self.obs = df['obs'].values
        self.error = self.fcst - self.obs
        # Si hay columna de fecha
        if 'date' in df.columns:
            self.date = pd.to_datetime(df['date'])
        else:
            self.date = None

    def scatter(self):
        plt.figure(figsize=(6, 6))
        plt.scatter(self.obs, self.fcst, alpha=0.6, edgecolors='k')
        min_val = min(self.obs.min(), self.fcst.min())
        max_val = max(self.obs.max(), self.fcst.max())
        plt.plot([min_val, max_val], [min_val, max_val], 'r--', label='Perfecto')
        plt.xlabel('Observaciones')
        plt.ylabel('Predicciones')
        plt.title('Scatter Plot')
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.show()

    def box_plots(self):
        fig, axes = plt.subplots(1, 2, figsize=(10, 5))
        axes[0].boxplot(self.fcst)
        axes[0].set_title('Predicciones')
        axes[0].set_ylabel('Valor')
        axes[0].grid(alpha=0.3)

        axes[1].boxplot(self.obs)
        axes[1].set_title('Observaciones')
        axes[1].set_ylabel('Valor')
        axes[1].grid(alpha=0.3)

        plt.suptitle('Box Plots')
        plt.tight_layout()
        plt.show()

    def bar_plot(self, diccionario):
        nombres = list(diccionario.keys())
        valores = list(diccionario.values())
        plt.figure(figsize=(8, 5))
        colores = ['#3498db', '#2ecc71', '#e74c3c', '#f39c12', '#9b59b6']
        barras = plt.bar(nombres, valores, color=colores[:len(nombres)], edgecolor='black')
        for bar, val in zip(barras, valores):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                     f'{val:.2f}', ha='center', va='bottom', fontweight='bold')
        plt.title('Scores de Verificación')
        plt.ylabel('Valor')
        plt.grid(True, alpha=0.3, axis='y')
        plt.tight_layout()
        plt.show()

    def time_serie(self):
        """Serie temporal del BIAS y RMSE diario (requiere columna 'date')"""
        if self.date is None:
            print("No hay columna 'date' en el dataframe. No se puede hacer time series.")
            return

        df = self.df.copy()
        df['error'] = self.error
        df['error2'] = self.error ** 2

        # Agrupar por fecha y calcular bias y rmse diarios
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

        plt.title('Serie temporal de BIAS y RMSE diarios')
        fig.legend(loc='upper left', bbox_to_anchor=(0.1, 0.9))
        fig.tight_layout()
        plt.show()

    def plot_rolling_mean(self, df, score='BIAS', frq=None, title=None, ylabel=None):
        """
        Calcula y dibuja la media móvil del score indicado.
        frq: lista con las frecuencias en días (ej. [1, 30, 90])
        """
        if frq is None:
            frq = [1, 30, 90]

        if self.date is None:
            print("No hay columna 'date'. No se puede calcular media móvil.")
            return

        df = df.copy()
        df['error'] = self.error
        df['error2'] = self.error ** 2

        # Calcular el score diario según elección
        if score.upper() == 'BIAS':
            daily = df.groupby('date')['error'].mean().reset_index(name='score')
        elif score.upper() == 'RMSE':
            daily = df.groupby('date')['error2'].apply(lambda x: np.sqrt(np.mean(x))).reset_index(name='score')
        else:
            raise ValueError("score debe ser 'BIAS' o 'RMSE'")

        daily = daily.sort_values('date')

        plt.figure(figsize=(12, 5))
        # Línea original (frecuencia 1)
        plt.plot(daily['date'], daily['score'], color='lightgray', alpha=0.7, label='Diario')

        colores = ['blue', 'orange', 'green']
        for i, f in enumerate(frq):
            if f > 1:
                rolling = daily['score'].rolling(window=f, center=True).mean()
                plt.plot(daily['date'], rolling, color=colores[i % len(colores)], linewidth=2,
                         label=f'Media móvil {f} días')

        plt.xlabel('Fecha')
        plt.ylabel(ylabel if ylabel else score)
        plt.title(title if title else f'Media móvil del {score}')
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.show()


# ============================================================
# CLASE StationVerification simulada (lee CSV en lugar de GRIB)
# ============================================================
class StationVerification:
    """
    Simula la clase original. Lee un fichero CSV con columnas:
        date, fcst, obs
    y devuelve un dataframe.
    """
    def __init__(self, obs_files, grib_files, station, field, ini, end, interval):
        # Ignoramos los parámetros complejos y cargamos datos desde un CSV predefinido.
        # El CSV debe llamarse 'datos_diarios.csv' en la misma carpeta.
        self.csv_path = os.path.join(os.path.dirname(__file__), 'datos_diarios.csv')
        if os.path.exists(self.csv_path):
            self.values = pd.read_csv(self.csv_path)
            self.values['date'] = pd.to_datetime(self.values['date'])
            print(f"Datos cargados desde {self.csv_path}")
        else:
            print(f"No se encontró {self.csv_path}. Generando datos de ejemplo...")
            self.values = self._generar_datos_ejemplo(ini, end)
            self.values.to_csv(self.csv_path, index=False)
            print(f"Datos de ejemplo guardados en {self.csv_path}")

    def _generar_datos_ejemplo(self, ini, end):
        """Crea un dataframe diario sintético con sesgo y ruido."""
        fechas = pd.date_range(ini, end, freq='D')
        np.random.seed(42)
        obs_base = 10 + 5 * np.sin(2 * np.pi * np.arange(len(fechas)) / 365)  # ciclo anual
        obs = obs_base + np.random.normal(0, 2, len(fechas))
        fcst = obs + 1.5 + np.random.normal(0, 3, len(fechas))  # sesgo + ruido
        df = pd.DataFrame({'date': fechas, 'fcst': fcst, 'obs': obs})
        return df


# ============================================================
# FUNCIONES DE LA PRÁCTICA
# ============================================================

def scatter_plot(df):
    print("\n ===== SCATTER PLOT ========\n")
    g1 = Grafico(df)
    g1.scatter()

def box_plot(df):
    print("\n ===== BOX PLOT ========\n")
    g1 = Grafico(df)
    g1.box_plots()

def score_continuos(df):
    s = Score(df)
    print("\n ==== SCORES CONTINUOS: Forecasts and Observations =======\n")
    print(f" unconditional bias: {s.get_unconditional_bias():5.2f}")
    print(f" bias:               {s.get_bias():5.2f}")
    print(f" rmse:               {s.get_rmse():5.2f}")
    print(f" mae:                {s.get_mae():5.2f}")
    print(f" nmae:               {s.get_nmae():5.2f}")
    print(f" corr:               {s.calcularCorrelacion():5.2f}")

def bar_plot(df):
    print("\n ==== BAR PLOT =======\n")
    s = Score(df)
    diccionario = {
        'UnBIAS': s.get_unconditional_bias(),
        'BIAS': s.get_bias(),
        'RMSE': s.get_rmse(),
        'MAE': s.get_mae(),
        'NMAE': s.get_nmae()
    }
    g1 = Grafico(df)
    g1.bar_plot(diccionario)

def time_serie(df):
    grf = Grafico(df)
    grf.time_serie()

def media_movil(df, score=None, frq=None, title=None, ylabel=None):
    grf = Grafico(df)
    grf.plot_rolling_mean(df, score=score, frq=frq, title=title, ylabel=ylabel)