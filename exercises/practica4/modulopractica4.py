# -*- coding: utf-8 -*-
"""
PRÁCTICA 4: Herramientas de verificación completas.
Versión standalone Python 3
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import datetime

# ============================================================
# CLASES AUXILIARES (Score, Grafico) – similares a prácticas anteriores
# ============================================================
class Score:
    def __init__(self, df):
        self.df = df
        self.fcst = df['Forecasts'].values if 'Forecasts' in df.columns else df['fcst'].values
        self.obs = df['Observations'].values if 'Observations' in df.columns else df['obs'].values
        self.error = self.fcst - self.obs

    def get_estadisticos(self):
        """Devuelve unconditional bias, bias, rmse, mae, nmae"""
        un_bias = np.mean(self.fcst) - np.mean(self.obs)
        bias = np.mean(self.error)
        rmse = np.sqrt(np.mean(self.error ** 2))
        mae = np.mean(np.abs(self.error))
        nmae = mae / np.mean(self.obs)
        return un_bias, bias, rmse, mae, nmae

    def calcularCorrelacion(self):
        return np.corrcoef(self.fcst, self.obs)[0, 1]


class Grafico:
    def __init__(self, df):
        self.df = df

    def scatter(self, titulo=None, variable=None):
        fcst = self.df['Forecasts'].values if 'Forecasts' in self.df.columns else self.df['fcst'].values
        obs = self.df['Observations'].values if 'Observations' in self.df.columns else self.df['obs'].values
        plt.figure(figsize=(6, 6))
        plt.scatter(obs, fcst, alpha=0.6, edgecolors='k')
        min_val = min(obs.min(), fcst.min())
        max_val = max(obs.max(), fcst.max())
        plt.plot([min_val, max_val], [min_val, max_val], 'r--', label='Perfecto')
        plt.xlabel('Observaciones')
        plt.ylabel('Predicciones')
        tit = titulo if titulo else 'Scatter Plot'
        if variable:
            tit = f'{variable} - {tit}'
        plt.title(tit)
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.show()

    def box_plots(self, titulo=None):
        fcst = self.df['Forecasts'].values if 'Forecasts' in self.df.columns else self.df['fcst'].values
        obs = self.df['Observations'].values if 'Observations' in self.df.columns else self.df['obs'].values
        fig, axes = plt.subplots(1, 2, figsize=(10, 5))
        axes[0].boxplot(fcst)
        axes[0].set_title('Predicciones')
        axes[0].set_ylabel('Valor')
        axes[0].grid(alpha=0.3)
        axes[1].boxplot(obs)
        axes[1].set_title('Observaciones')
        axes[1].set_ylabel('Valor')
        axes[1].grid(alpha=0.3)
        if titulo:
            plt.suptitle(titulo)
        plt.tight_layout()
        plt.show()

    @staticmethod
    def time_serie_estatico(df, titulo=None):
        """Gráfico de serie temporal con Predicciones y Observaciones."""
        fcst = df['Forecasts'].values if 'Forecasts' in df.columns else df['fcst'].values
        obs = df['Observations'].values if 'Observations' in df.columns else df['obs'].values
        fechas = df.index if isinstance(df.index, pd.DatetimeIndex) else pd.to_datetime(df['date'] if 'date' in df.columns else df.index)
        plt.figure(figsize=(12, 5))
        plt.plot(fechas, obs, label='Observaciones', color='blue', alpha=0.7)
        plt.plot(fechas, fcst, label='Predicciones', color='red', alpha=0.7)
        plt.xlabel('Fecha')
        plt.ylabel('Valor')
        tit = titulo if titulo else 'Serie temporal'
        plt.title(tit)
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.show()

    @staticmethod
    def other_rolling_mean_plot(df, nsamples=1, freqSt=None, serie='Observations', variable=None):
        """
        Calcula y dibuja la media móvil de la serie especificada.
        serie: 'Observations', 'Forecasts' o 'Error'
        """
        if serie in ['Observations', 'Forecasts']:
            datos = df[serie].values if serie in df.columns else (df['obs'] if serie=='Observations' else df['fcst'])
        elif serie == 'Error':
            fcst = df['Forecasts'].values if 'Forecasts' in df.columns else df['fcst'].values
            obs = df['Observations'].values if 'Observations' in df.columns else df['obs'].values
            datos = fcst - obs
        else:
            raise ValueError("serie debe ser 'Observations', 'Forecasts' o 'Error'")

        # Si nsamples > 1, calculamos media móvil centrada
        s = pd.Series(datos)
        if nsamples > 1:
            rolling = s.rolling(window=nsamples, center=True).mean()
        else:
            rolling = s

        fechas = df.index if isinstance(df.index, pd.DatetimeIndex) else pd.to_datetime(df['date'] if 'date' in df.columns else df.index)

        plt.figure(figsize=(12, 5))
        plt.plot(fechas, datos, color='lightgray', alpha=0.5, label='Original')
        if nsamples > 1:
            plt.plot(fechas, rolling, color='blue', linewidth=2, label=f'Media móvil {nsamples} muestras')
        tit = f'Media móvil de {serie}'
        if variable:
            tit = f'{variable} - {tit}'
        if freqSt:
            tit += f' (frec. original: {freqSt})'
        plt.title(tit)
        plt.xlabel('Fecha')
        plt.ylabel('Valor')
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.show()


# ============================================================
# FUNCIONES DE LA PRÁCTICA 4
# ============================================================

def CrearDatos(tipo="Horario", xmedia=0.0, xsigma=1.0):
    """
    Crea un DataFrame con datos aleatorios gaussianos.
    tipo: "Horario" (8760 filas, frecuencia horaria) o "Diario" (365 filas, diaria)
    """
    if tipo.upper() == "HORARIO":
        NF = 8760
        fq = '1H'
    else:
        NF = 365
        fq = '1D'
    NC = 3
    fechas = pd.date_range('2014-01-01', periods=NF, freq=fq)
    df = pd.DataFrame(
        xmedia + xsigma * np.random.randn(NF, NC),
        columns=['Observations', 'Forecasts', 'Error'],
        index=fechas
    )
    # El error se recalcula para que coincida exactamente con Forecasts - Observations
    df['Error'] = df['Forecasts'] - df['Observations']
    return df


def MostrarScatterPlot(ds, variable=None):
    g = Grafico(ds.df if hasattr(ds, 'df') else ds)  # admite DataSet o DataFrame
    g.scatter(None, variable)


def MostrarBoxPlot(ds, titulo=None):
    g = Grafico(ds.df if hasattr(ds, 'df') else ds)
    g.box_plots(titulo)


def MostrarScores(ds, titulo=None):
    s = Score(ds.df if hasattr(ds, 'df') else ds)
    un_bias, bias, rmse, mae, nmae = s.get_estadisticos()
    corr = s.calcularCorrelacion()
    print(f"\n -------- ESTADISTICOS {titulo if titulo else ''} ----------------------")
    print(f" unconditional bias      : ...............{un_bias:7.2f}")
    print(f" bias                    : ...............{bias:7.2f}")
    print(f" rmse                    : ...............{rmse:7.2f}")
    print(f" mae                     : ...............{mae:7.2f}")
    print(f" nmae                    : ...............{nmae:7.2f}")
    print(f" corr datos cont         :................{corr:5.2f}")
    print()


def DibujarSerieTemporal(ds, titulo=None):
    Grafico.time_serie_estatico(ds.df if hasattr(ds, 'df') else ds, titulo)


def MostrarMediasMoviles(ds, nsamples=1, freqSt=None, variable=None):
    """
    Muestra tres gráficos: medias móviles de Observaciones, Predicciones y Error.
    """
    df = ds.df if hasattr(ds, 'df') else ds
    Grafico.other_rolling_mean_plot(df, nsamples, freqSt, 'Observations', variable)
    Grafico.other_rolling_mean_plot(df, nsamples, freqSt, 'Forecasts', variable)
    Grafico.other_rolling_mean_plot(df, nsamples, freqSt, 'Error', variable)


# ============================================================
# DataSet simulado (si se necesita)
# ============================================================
class DataSet:
    def __init__(self, df):
        self.df = df