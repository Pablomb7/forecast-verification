
# -*- coding: utf-8 -*-
"""
PRÁCTICA 1: Variables continuas. Datos de Stanski/Orlanskii
Versión standalone Python 3 - sin dependencia de src
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

# ============================================================
# CLASE DataSet (mínima)
# ============================================================
class DataSet:
    def __init__(self, df):
        self.df = df

    @staticmethod
    def LeerDataSet(infile):
        df = pd.read_csv(infile)
        return DataSet(df)

    def valores_continuos(self):
        fcst = self.df['fcst'].values
        obs = self.df['obs'].values
        error = fcst - obs
        return fcst, obs, error

    @staticmethod
    def mean(x):
        return np.mean(x)

    @staticmethod
    def median(x):
        return np.median(x)

    @staticmethod
    def var(x):
        return np.var(x)

    @staticmethod
    def std(x):
        return np.std(x)

    @staticmethod
    def IQR(x):
        q75, q25 = np.percentile(x, [75, 25])
        return q75 - q25


# ============================================================
# CLASE Score (mínima)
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
# CLASE Grafico (mínima)
# ============================================================
class Grafico:
    def __init__(self, df):
        self.df = df
        self.fcst = df['fcst'].values
        self.obs = df['obs'].values

    def scatter(self):
        plt.figure(figsize=(6, 6))
        plt.scatter(self.obs, self.fcst, color='blue', s=60, label='Datos')
        # Línea diagonal perfecta
        min_val = min(self.obs.min(), self.fcst.min())
        max_val = max(self.obs.max(), self.fcst.max())
        plt.plot([min_val, max_val], [min_val, max_val], 'r--', label='Perfecto (y=x)')
        plt.xlabel('Observaciones')
        plt.ylabel('Predicciones')
        plt.title('Scatter Plot: Predicciones vs Observaciones')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()

    def box_plots(self):
        fig, axes = plt.subplots(1, 2, figsize=(10, 5))
        
        # Box plot predicciones
        axes[0].boxplot(self.fcst)
        axes[0].set_title('Predicciones')
        axes[0].set_ylabel('Temperatura (ºC)')
        axes[0].grid(True, alpha=0.3)
        
        # Box plot observaciones
        axes[1].boxplot(self.obs)
        axes[1].set_title('Observaciones')
        axes[1].set_ylabel('Temperatura (ºC)')
        axes[1].grid(True, alpha=0.3)
        
        plt.suptitle('Box Plots: Predicciones vs Observaciones')
        plt.tight_layout()
        plt.show()

    def bar_plot(self, diccionario):
        nombres = list(diccionario.keys())
        valores = list(diccionario.values())
        
        plt.figure(figsize=(8, 5))
        colores = ['#3498db', '#2ecc71', '#e74c3c', '#f39c12', '#9b59b6']
        barras = plt.bar(nombres, valores, color=colores[:len(nombres)], edgecolor='black')
        
        # Añadir valores encima de las barras
        for bar, val in zip(barras, valores):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                     f'{val:.2f}', ha='center', va='bottom', fontweight='bold')
        
        plt.title('Scores de Verificación')
        plt.ylabel('Valor')
        plt.grid(True, alpha=0.3, axis='y')
        plt.tight_layout()
        plt.show()


# ============================================================
# FUNCIONES DE LA PRÁCTICA
# ============================================================

def scatter_plot(infile):
    ds = DataSet.LeerDataSet(infile)
    print("\n ===== SCATTER PLOT ========\n")
    g1 = Grafico(ds.df)
    g1.scatter()


def box_plot(infile):
    ds = DataSet.LeerDataSet(infile)
    print("\n ===== BOX PLOT ========\n")
    g1 = Grafico(ds.df)
    g1.box_plots()


def score_continuos(infile):
    ds = DataSet.LeerDataSet(infile)
    fcst, obs, error = ds.valores_continuos()
    print("\n ===== SCORES CONTINUOS: Forecast or Observations ========\n")

    mediaObs = DataSet.mean(obs)
    print(f" media obs :........................ {mediaObs:5.2f}")

    mediaFcst = DataSet.mean(fcst)
    print(f" media fcst:........................ {mediaFcst:5.2f}")

    medianObs = DataSet.median(obs)
    print(f" mediana obs :...................... {medianObs:5.2f}")

    medianFcst = DataSet.median(fcst)
    print(f" mediana fcst:...................... {medianFcst:5.2f}")

    varObs = DataSet.var(obs)
    print(f" var obs   :........................ {varObs:5.2f}")

    varFcst = DataSet.var(fcst)
    print(f" var fcst  :........................ {varFcst:5.2f}")

    stdObs = DataSet.std(obs)
    print(f" std obs   :........................ {stdObs:5.2f}")

    stdFcst = DataSet.std(fcst)
    print(f" std fcst  :........................ {stdFcst:5.2f}")

    iqrObs = DataSet.IQR(obs)
    print(f" IQR obs   :........................ {iqrObs:5.2f}")

    iqrFcst = DataSet.IQR(fcst)
    print(f" IQR fcst  :........................ {iqrFcst:5.2f}")

    # Forecast and observation
    s = Score(ds.df)
    print("\n ==== SCORES CONTINUOS: Forecasts and Observations =======\n")
    uncbias_cont = s.get_unconditional_bias()
    print(f" unconditional bias datos cont:......{uncbias_cont:5.2f}")

    bias_cont = s.get_bias()
    print(f" bias datos cont:....................{bias_cont:5.2f}")

    rmse = s.get_rmse()
    print(f" rmse datos cont:....................{rmse:5.2f}")

    mae = s.get_mae()
    print(f" mae datos cont:....................{mae:5.2f}")

    nmae = s.get_nmae()
    print(f" nmae datos cont:....................{nmae:5.2f}")

    correlation = s.calcularCorrelacion()
    print(f" corr datos cont:....................{correlation:5.2f}")


def bar_plot(infile):
    ds = DataSet.LeerDataSet(infile)
    s = Score(ds.df)
    uncbias_cont = s.get_unconditional_bias()
    bias_cont = s.get_bias()
    rmse = s.get_rmse()
    mae = s.get_mae()
    nmae = s.get_nmae()
    
    diccionario = {
        'UnBIAS': uncbias_cont,
        'BIAS': bias_cont,
        'RMSE': rmse,
        'MAE': mae,
        'NMAE': nmae
    }
    g1 = Grafico(ds.df)
    g1.bar_plot(diccionario)