
# -*- coding: utf-8 -*-
"""
PRÁCTICA 5: Comparación modelo vs persistencia.
Versión standalone Python 3
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

# ============================================================
# CLASES AUXILIARES (Score, Grafico)
# ============================================================
class Score:
    def __init__(self, df):
        self.df = df
        # Se esperan columnas 'fcst' (modelo) y 'obs'
        self.fcst = df['fcst'].values
        self.obs = df['obs'].values
        self.error = self.fcst - self.obs

    def get_unconditional_bias(self):
        return np.mean(self.fcst) - np.mean(self.obs)

    def get_bias(self):
        return np.mean(self.error)

    def get_rmse(self):
        return np.sqrt(np.mean(self.error ** 2))

    def get_mae(self):
        return np.mean(np.abs(self.error))

    def get_nmae(self):
        return np.mean(np.abs(self.error)) / np.mean(self.obs)

    def calcularCorrelacion(self):
        return np.corrcoef(self.fcst, self.obs)[0, 1]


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
        nombres = list(diccionario.keys())
        valores = list(diccionario.values())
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

    def time_serie(self, title='Serie temporal de BIAS y RMSE'):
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

    def plot_rolling_mean(self, df, score='BIAS', frq=None, title='Media móvil', ylabel=None):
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
        plt.ylabel(ylabel if ylabel else score)
        plt.title(title)
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.show()


# ============================================================
# CLASE StationVerification simulada CON PERSISTENCIA
# ============================================================
class StationVerification:
    """
    Simula la carga de datos de ECMWF y observaciones, y calcula
    un DataFrame de comparación incluyendo la persistencia.
    """
    def __init__(self, obs_files, grib_files, station, field, ini, end, interval):
        self.station = station
        self.field = field
        self.ini = ini
        self.end = end
        # Genera datos sintéticos (modelo y observaciones)
        self.values = self._generar_datos_sinteticos()

    def _generar_datos_sinteticos(self):
        """Crea datos diarios de viento con sesgo y estacionalidad."""
        fechas = pd.date_range(self.ini, self.end, freq='D')
        n = len(fechas)
        dia = fechas.dayofyear
        # Ciclo anual de viento base
        viento_base = 8 + 4 * np.sin(2 * np.pi * (dia - 80) / 365)
        np.random.seed(42)
        # Observaciones con ruido
        obs = viento_base + np.random.normal(0, 2.0, n)
        # Modelo: observación + sesgo + ruido adicional
        sesgo_modelo = 1.2  # sobrestimación
        fcst_modelo = obs + sesgo_modelo + np.random.normal(0, 2.5, n)
        df = pd.DataFrame({
            'date': fechas,
            'obs': obs,
            'fcst': fcst_modelo   # predicción del modelo ECMWF
        })
        return df

    def calculate_persistence(self, days_persistence=1):
        """
        Añade al DataFrame una columna 'persistence' que es la observación
        desplazada 'days_persistence' días atrás (persistencia simple).
        Devuelve un nuevo DataFrame con columnas: date, obs, fcst (modelo), persistence.
        """
        df = self.values.copy()
        df = df.sort_values('date')
        df['persistence'] = df['obs'].shift(days_persistence)
        # Eliminar filas sin dato de persistencia
        df = df.dropna(subset=['persistence']).reset_index(drop=True)
        return df


# ============================================================
# FUNCIONES DE LA PRÁCTICA 5
# ============================================================
def scatter_plot(df):
    print("\n ===== SCATTER PLOT (modelo vs obs) ========\n")
    g1 = Grafico(df)
    g1.scatter(title='Modelo ECMWF vs Observaciones')

def box_plot(df):
    print("\n ===== BOX PLOT ========\n")
    g1 = Grafico(df)
    g1.box_plots(title='Modelo vs Observaciones')

def score_continuos(df):
    s = Score(df)
    print("\n ==== SCORES CONTINUOS (Modelo) =======\n")
    print(f" unconditional bias: {s.get_unconditional_bias():5.2f}")
    print(f" bias              : {s.get_bias():5.2f}")
    print(f" rmse              : {s.get_rmse():5.2f}")
    print(f" mae               : {s.get_mae():5.2f}")
    print(f" nmae              : {s.get_nmae():5.2f}")
    print(f" correlación       : {s.calcularCorrelacion():5.2f}")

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
    g1.bar_plot(diccionario, title='Scores del modelo ECMWF')

def time_serie(df):
    grf = Grafico(df)
    grf.time_serie(title='Serie temporal de BIAS y RMSE (modelo)')

def media_movil(df, score=None, frq=None, title=None, ylabel=None):
    grf = Grafico(df)
    grf.plot_rolling_mean(df, score=score, frq=frq, title=title, ylabel=ylabel)