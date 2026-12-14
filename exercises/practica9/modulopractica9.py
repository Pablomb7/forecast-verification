# -*- coding: utf-8 -*-
"""
PRÁCTICA 9: Verificación de precipitación. Umbrales múltiples.
Versión standalone Python 3 - Completa
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import re
import os
from datetime import datetime

# ============================================================
# CLASE Score
# ============================================================
class Score:
    def __init__(self, df):
        self.df = df
        fcst_col = 'Forecasts' if 'Forecasts' in df.columns else 'fcst'
        obs_col = 'Observations' if 'Observations' in df.columns else 'obs'
        self.fcst = df[fcst_col].values
        self.obs = df[obs_col].values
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
        return np.mean(np.abs(self.error)) / np.mean(np.abs(self.obs))
    def calcularCorrelacion(self):
        return np.corrcoef(self.fcst, self.obs)[0, 1]


# ============================================================
# CLASE Grafico (completa)
# ============================================================
class Grafico:
    def __init__(self, df):
        self.df = df
        fcst_col = 'Forecasts' if 'Forecasts' in df.columns else 'fcst'
        obs_col = 'Observations' if 'Observations' in df.columns else 'obs'
        self.fcst = df[fcst_col].values
        self.obs = df[obs_col].values
        self.error = self.fcst - self.obs
        if 'DATE' in df.columns:
            self.date = pd.to_datetime(df['DATE'])
        elif 'date' in df.columns:
            self.date = pd.to_datetime(df['date'])
        else:
            self.date = None

    def scatter(self, umbral=None, titulo='Scatter Plot'):
        plt.figure(figsize=(6, 6))
        plt.scatter(self.obs, self.fcst, alpha=0.3, edgecolors='none')
        min_val = min(self.obs.min(), self.fcst.min())
        max_val = max(self.obs.max(), self.fcst.max())
        plt.plot([min_val, max_val], [min_val, max_val], 'r--', label='Perfecto')
        if umbral is not None:
            plt.axhline(y=umbral, color='green', linestyle='--', label=f'Umbral fcst={umbral}')
            plt.axvline(x=umbral, color='orange', linestyle='--', label=f'Umbral obs={umbral}')
        plt.xlabel('Observaciones (mm)')
        plt.ylabel('Predicciones (mm)')
        plt.title(titulo)
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.show()

    def box_plots(self, titulo=None):
        fig, axes = plt.subplots(1, 2, figsize=(10, 5))
        axes[0].boxplot(self.fcst)
        axes[0].set_title('Predicciones')
        axes[0].set_ylabel('Precipitación (mm)')
        axes[0].grid(alpha=0.3)
        axes[1].boxplot(self.obs)
        axes[1].set_title('Observaciones')
        axes[1].set_ylabel('Precipitación (mm)')
        axes[1].grid(alpha=0.3)
        if titulo:
            plt.suptitle(titulo)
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
            print("No hay columna 'DATE'. No se puede hacer time series.")
            return
        df = self.df.copy()
        df['error'] = self.error
        df['error2'] = self.error ** 2
        daily = df.groupby('DATE').agg(
            bias=('error', 'mean'),
            rmse=('error2', lambda x: np.sqrt(np.mean(x)))
        ).reset_index()
        daily['DATE'] = pd.to_datetime(daily['DATE'])
        fig, ax1 = plt.subplots(figsize=(12, 5))
        color1 = 'tab:blue'
        ax1.plot(daily['DATE'], daily['bias'], color=color1, label='BIAS')
        ax1.set_xlabel('Fecha')
        ax1.set_ylabel('BIAS (mm)', color=color1)
        ax1.tick_params(axis='y', labelcolor=color1)
        ax1.grid(alpha=0.3)
        ax2 = ax1.twinx()
        color2 = 'tab:red'
        ax2.plot(daily['DATE'], daily['rmse'], color=color2, label='RMSE')
        ax2.set_ylabel('RMSE (mm)', color=color2)
        ax2.tick_params(axis='y', labelcolor=color2)
        plt.title(title)
        fig.legend(loc='upper left', bbox_to_anchor=(0.1, 0.9))
        fig.tight_layout()
        plt.show()

    def plot_rolling_mean(self, df, score='BIAS', frq=None, title='Media móvil', ylabel=None):
        if frq is None:
            frq = [1, 30, 90]
        if self.date is None:
            print("No hay columna 'DATE'.")
            return
        df = df.copy()
        df['error'] = self.error
        df['error2'] = self.error ** 2
        if score.upper() == 'BIAS':
            daily = df.groupby('DATE')['error'].mean().reset_index(name='score')
        elif score.upper() == 'RMSE':
            daily = df.groupby('DATE')['error2'].apply(lambda x: np.sqrt(np.mean(x))).reset_index(name='score')
        else:
            raise ValueError("score debe ser 'BIAS' o 'RMSE'")
        daily['DATE'] = pd.to_datetime(daily['DATE'])
        daily = daily.sort_values('DATE')
        plt.figure(figsize=(12, 5))
        plt.plot(daily['DATE'], daily['score'], color='lightgray', alpha=0.7, label='Diario')
        colores = ['blue', 'orange', 'green']
        for i, f in enumerate(frq):
            if f > 1:
                rolling = daily['score'].rolling(window=f, center=True).mean()
                plt.plot(daily['DATE'], rolling, color=colores[i % len(colores)], linewidth=2,
                         label=f'Media móvil {f} días')
        plt.xlabel('Fecha')
        plt.ylabel(ylabel if ylabel else score)
        plt.title(title)
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.show()

    @staticmethod
    def roc_plot(hitRate, fAlarm, titulo='Curva ROC'):
        plt.figure(figsize=(6, 6))
        plt.plot(fAlarm, hitRate, 'b-', linewidth=2, label='ROC')
        plt.plot([0, 1], [0, 1], 'r--', label='Sin skill (azar)')
        plt.xlabel('False Alarm Rate (FPR)')
        plt.ylabel('Hit Rate (TPR)')
        plt.title(titulo)
        plt.legend()
        plt.grid(alpha=0.3)
        plt.xlim(0, 1)
        plt.ylim(0, 1)
        plt.tight_layout()
        plt.show()


# ============================================================
# CLASE CategoricosBinarios
# ============================================================
class CategoricosBinarios:
    def __init__(self, df, umbralExp):
        self.df = df
        fcst_col = 'Forecasts' if 'Forecasts' in df.columns else 'fcst'
        obs_col = 'Observations' if 'Observations' in df.columns else 'obs'
        self.fcst = df[fcst_col].values
        self.obs = df[obs_col].values
        match = re.match(r'([<>=!]+)\s*([-\d.]+)', umbralExp)
        if not match:
            raise ValueError("umbralExp debe ser como '>5.0' o '<0.5'")
        self.op = match.group(1)
        self.threshold = float(match.group(2))
        self.fcst_bin = self._aplicar_op(self.fcst)
        self.obs_bin = self._aplicar_op(self.obs)
        self.A = np.sum(self.fcst_bin & self.obs_bin)
        self.B = np.sum(self.fcst_bin & ~self.obs_bin)
        self.C = np.sum(~self.fcst_bin & self.obs_bin)
        self.D = np.sum(~self.fcst_bin & ~self.obs_bin)
        self.N = self.A + self.B + self.C + self.D

    def _aplicar_op(self, arr):
        if self.op == '>':
            return arr > self.threshold
        elif self.op == '>=':
            return arr >= self.threshold
        elif self.op == '<':
            return arr < self.threshold
        elif self.op == '<=':
            return arr <= self.threshold
        else:
            raise ValueError("Operador no soportado: " + self.op)

    def PrintContingencyMatrix(self):
        print("\n               Observación SI    Observación NO")
        print(f"Predicción SI       {self.A:6d}          {self.B:6d}")
        print(f"Predicción NO       {self.C:6d}          {self.D:6d}")
        print(f"\nTotal de eventos: {self.N}")

    def proportion_correct(self):
        return (self.A + self.D) / self.N
    def calculate_hit_rate(self):
        return self.A / (self.A + self.C) if (self.A + self.C) > 0 else np.nan
    def calculate_far(self):
        return self.B / (self.B + self.D) if (self.B + self.D) > 0 else np.nan
    def critical_success_index(self):
        denom = self.A + self.B + self.C
        return self.A / denom if denom > 0 else np.nan
    def odds_ratio(self):
        num = self.A * self.D
        denom = self.B * self.C
        return num / denom if denom > 0 else np.nan
    def calculate_prob_of_false_detection(self):
        return self.calculate_far()
    def calculate_bias_categorico(self):
        denom = self.A + self.C
        return (self.A + self.B) / denom if denom > 0 else np.nan
    def calculate_tss(self):
        return self.calculate_hit_rate() - self.calculate_far()
    def calculate_fbi(self):
        return self.calculate_bias_categorico()


# ============================================================
# CLASE DataSet
# ============================================================
class DataSet:
    def __init__(self, df):
        self.df = df


# ============================================================
# CLASE StationVerification para PRECIPITACIÓN
# ============================================================
class StationVerification:
    """
    Simula datos de precipitación diaria para una estación y modelo.
    Genera datos sintéticos con características realistas de precipitación
    (muchos ceros, eventos extremos, sesgo).
    """

    @staticmethod
    def from_csv(file_name, estacion, mod, variable):
        """
        Intenta cargar desde CSV. Si no existe, genera datos sintéticos
        y los guarda.
        """
        if os.path.exists(file_name):
            print(f"Cargando datos desde {file_name}...")
            df = pd.read_csv(file_name)
            df['DATE'] = pd.to_datetime(df['DATE'])
            return df
        else:
            print(f"Archivo {file_name} no encontrado. Generando datos sintéticos...")
            return StationVerification._generar_datos_precip(estacion, mod, file_name)

    @staticmethod
    def _generar_datos_precip(estacion, mod, file_name):
        """
        Genera datos sintéticos realistas de precipitación diaria.
        """
        np.random.seed(hash(estacion + mod) % 2**32)

        # 4 años de datos (2012-2015) para La Coruña
        fechas = pd.date_range('2012-01-01', '2015-12-31', freq='D')
        n = len(fechas)
        dia = fechas.dayofyear

        # Características climáticas según estación
        if estacion == '08002':  # La Coruña (lluviosa)
            prob_lluvia = 0.40
            media_precip = 5.0
            sesgo_modelo = 0.5
        elif estacion == '08181':  # Barcelona (más seca)
            prob_lluvia = 0.20
            media_precip = 3.0
            sesgo_modelo = 0.3
        elif estacion == '08085':  # Pamplona
            prob_lluvia = 0.30
            media_precip = 4.0
            sesgo_modelo = -0.2
        else:
            prob_lluvia = 0.25
            media_precip = 3.0
            sesgo_modelo = 0.0

        # Ciclo estacional: más lluvia en invierno (día 1-60 y 300-365)
        factor_estacional = 0.5 + 0.5 * np.cos(2 * np.pi * (dia - 15) / 365)

        # Generar observaciones
        obs = np.zeros(n)
        llueve = np.random.random(n) < (prob_lluvia * factor_estacional)
        # Cantidad: distribución gamma (solo positivos) escalada
        cantidad = np.random.exponential(media_precip, n)
        obs[llueve] = cantidad[llueve]

        # Generar predicciones (modelo)
        fcst = np.zeros(n)
        # El modelo predice lluvia con cierto acierto
        predice_lluvia = llueve.copy()
        # Algunas falsas alarmas
        falsas_alarmas = np.random.random(n) < 0.05
        predice_lluvia = predice_lluvia | falsas_alarmas
        # Algunos fallos
        fallos = np.random.random(n) < 0.10
        predice_lluvia[fallos & llueve] = False

        fcst[predice_lluvia] = np.maximum(0,
            obs[predice_lluvia] + sesgo_modelo + np.random.normal(0, 2.0, np.sum(predice_lluvia)))

        df = pd.DataFrame({
            'DATE': fechas,
            'Forecasts': fcst,
            'Observations': obs,
            'Error': fcst - obs
        })

        # Guardar para futuras ejecuciones
        df.to_csv(file_name, index=False)
        print(f"Datos sintéticos guardados en {file_name}")
        return df


# ============================================================
# FUNCIONES DE LA PRÁCTICA 9
# ============================================================

def score_continuos(df):
    s = Score(df)
    print("\n ==== SCORES CONTINUOS ====\n")
    print(f" unconditional bias : {s.get_unconditional_bias():5.2f}")
    print(f" bias               : {s.get_bias():5.2f}")
    print(f" rmse               : {s.get_rmse():5.2f}")
    print(f" mae                : {s.get_mae():5.2f}")
    print(f" nmae               : {s.get_nmae():5.2f}")
    print(f" correlación        : {s.calcularCorrelacion():5.2f}")

def bar_plot(df):
    print("\n ==== BAR PLOT ====\n")
    s = Score(df)
    diccionario = {
        'UnBIAS': s.get_unconditional_bias(),
        'BIAS': s.get_bias(),
        'RMSE': s.get_rmse(),
        'MAE': s.get_mae(),
        'NMAE': s.get_nmae()
    }
    g1 = Grafico(df)
    g1.bar_plot(diccionario, title='Scores Continuos - Precipitación')

def time_serie(df):
    grf = Grafico(df)
    grf.time_serie(title='Serie temporal de BIAS y RMSE - Precipitación')

def media_movil(df, score=None, frq=None, title=None, ylabel=None):
    grf = Grafico(df)
    grf.plot_rolling_mean(df, score=score, frq=frq, title=title, ylabel=ylabel)

def MostrarScatterPlot(ds, umbral=None):
    g = Grafico(ds.df if hasattr(ds, 'df') else ds)
    g.scatter(umbral, titulo=f'Scatter plot (umbral={umbral} mm)')

def MostrarBoxPlot(ds, titulo=None):
    g = Grafico(ds.df if hasattr(ds, 'df') else ds)
    g.box_plots(titulo)

def MostrarScoresCategoricos(ds, umbralExp, variable=None):
    print(f"\n--- Scores categóricos para {variable} ({umbralExp}) ---")
    cb = CategoricosBinarios(ds.df, umbralExp)
    print("\n  Matriz de contingencia \n ")
    cb.PrintContingencyMatrix()
    print("\n" + "-"*50)
    pc = cb.proportion_correct()
    far = cb.calculate_far()
    hRate = cb.calculate_hit_rate()
    csi = cb.critical_success_index()
    odds = cb.odds_ratio()
    probFD = cb.calculate_prob_of_false_detection()
    biasCat = cb.calculate_bias_categorico()
    tss = cb.calculate_tss()
    fbi = cb.calculate_fbi()
    print(f" proportion correct      : {pc:5.3f}")
    print(f" false alarm rate        : {far:5.3f}")
    print(f" critical success index  : {csi:5.3f}")
    print(f" odds ratio              : {odds:5.2f}")
    print(f" prob of False Detection : {probFD:5.3f}")
    print(f" bias categorico         : {biasCat:5.2f}")
    print(f" hit rate                : {hRate:5.3f}")
    print(f" tss                     : {tss:5.3f}")
    print(f" fbi                     : {fbi:5.2f}")
    print(" \n ****** FIN RESULTADOS SCORES ****** \n")

def MostrarScoresCategoricos2(ds, umbralExp, variable=None):
    """Versión compacta: imprime una línea con los scores."""
    cb = CategoricosBinarios(ds.df, umbralExp)
    pc = cb.proportion_correct()
    far = cb.calculate_far()
    hRate = cb.calculate_hit_rate()
    csi = cb.critical_success_index()
    odds = cb.odds_ratio()
    probFD = cb.calculate_prob_of_false_detection()
    biasCat = cb.calculate_bias_categorico()
    tss = cb.calculate_tss()
    fbi = cb.calculate_fbi()
    print(f"{pc:5.3f} {far:5.3f} {csi:5.3f} {odds:5.2f} {probFD:5.3f} {biasCat:5.2f} {hRate:5.3f} {tss:5.3f} {fbi:5.2f}")

def DibujarCurvaROC(ds, umbralExp, titulo='Curva ROC'):
    df = ds.df if hasattr(ds, 'df') else ds
    fcst_col = 'Forecasts' if 'Forecasts' in df.columns else 'fcst'
    obs_col = 'Observations' if 'Observations' in df.columns else 'obs'
    fcst = df[fcst_col].values
    obs = df[obs_col].values
    match = re.match(r'([<>=!]+)', umbralExp)
    if not match:
        raise ValueError("umbralExp no válido")
    op = match.group(1)
    umbrales = np.percentile(fcst[fcst > 0], np.linspace(0, 100, 50)) if np.any(fcst > 0) else np.linspace(0, 1, 50)
    hitRates, fAlarms = [], []
    for u in umbrales:
        if op in ('>', '>='):
            fcst_bin = fcst > u
            obs_bin = obs > u
        else:
            fcst_bin = fcst < u
            obs_bin = obs < u
        A = np.sum(fcst_bin & obs_bin)
        B = np.sum(fcst_bin & ~obs_bin)
        C = np.sum(~fcst_bin & obs_bin)
        D = np.sum(~fcst_bin & ~obs_bin)
        TPR = A / (A + C) if (A + C) > 0 else 0
        FPR = B / (B + D) if (B + D) > 0 else 0
        hitRates.append(TPR)
        fAlarms.append(FPR)
    Grafico.roc_plot(np.array(hitRates), np.array(fAlarms), titulo=titulo)