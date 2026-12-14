# -*- coding: utf-8 -*-
"""
PRÁCTICA 8: Comparación de scores categóricos entre estaciones.
Versión standalone Python 3
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import re
import os

# ============================================================
# CLASE Grafico
# ============================================================
class Grafico:
    def __init__(self, df):
        self.df = df
        fcst_col = 'Forecasts' if 'Forecasts' in df.columns else 'fcst'
        obs_col = 'Observations' if 'Observations' in df.columns else 'obs'
        self.fcst = df[fcst_col].values
        self.obs = df[obs_col].values

    def scatter(self, umbral=None, titulo='Scatter Plot'):
        plt.figure(figsize=(6, 6))
        plt.scatter(self.obs, self.fcst, alpha=0.4, edgecolors='none')
        min_val = min(self.obs.min(), self.fcst.min())
        max_val = max(self.obs.max(), self.fcst.max())
        plt.plot([min_val, max_val], [min_val, max_val], 'r--', label='Perfecto')
        if umbral is not None:
            plt.axhline(y=umbral, color='green', linestyle='--', label=f'Umbral fcst={umbral}')
            plt.axvline(x=umbral, color='orange', linestyle='--', label=f'Umbral obs={umbral}')
        plt.xlabel('Observaciones (m/s)')
        plt.ylabel('Predicciones (m/s)')
        plt.title(titulo)
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.show()

    def box_plots(self, titulo=None):
        fig, axes = plt.subplots(1, 2, figsize=(10, 5))
        axes[0].boxplot(self.fcst)
        axes[0].set_title('Predicciones')
        axes[0].set_ylabel('Velocidad viento (m/s)')
        axes[0].grid(alpha=0.3)
        axes[1].boxplot(self.obs)
        axes[1].set_title('Observaciones')
        axes[1].set_ylabel('Velocidad viento (m/s)')
        axes[1].grid(alpha=0.3)
        if titulo:
            plt.suptitle(titulo)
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
            raise ValueError("umbralExp debe ser como '>5.0'")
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
# CLASE StationVerification simulada CON DATOS SINTÉTICOS
# ============================================================
class StationVerification:
    """
    Genera datos diarios de viento específicos para cada estación
    con características diferenciadas.
    """
    def __init__(self, obs_files, grib_files, station, field, ini, end, interval):
        self.station = station
        self.field = field
        self.ini = ini
        self.end = end
        self.interval = interval
        self.values = self._generar_datos()

    def _generar_datos(self):
        """Genera datos diarios con regímenes de viento distintos por estación."""
        np.random.seed(hash(self.station) % 2**32)
        fechas = pd.date_range(self.ini, self.end, freq='D')
        n = len(fechas)
        dia = fechas.dayofyear
        hora = 12  # mediodía (simplificación)

        # Características específicas por estación
        if self.station == "08181":  # Barcelona/Aeropuerto (costera)
            viento_medio = 6.5
            amp_estacional = 2.0
            amp_diurna = 2.5  # brisas fuertes
            sesgo_modelo = 0.5
            ruido_obs = 1.5
            ruido_fcst = 2.0
        elif self.station == "08221":  # Madrid/Barajas (interior)
            viento_medio = 5.0
            amp_estacional = 1.5
            amp_diurna = 1.0
            sesgo_modelo = 1.2
            ruido_obs = 1.8
            ruido_fcst = 2.2
        elif self.station == "08085":  # Pamplona/Noain (orografía compleja)
            viento_medio = 7.0
            amp_estacional = 3.0
            amp_diurna = 2.0
            sesgo_modelo = -0.8
            ruido_obs = 2.2
            ruido_fcst = 2.8
        else:
            viento_medio = 5.0
            amp_estacional = 1.0
            amp_diurna = 1.0
            sesgo_modelo = 0.0
            ruido_obs = 1.5
            ruido_fcst = 1.5

        # Viento base (ciclo estacional: máximo en primavera ~día 80)
        viento_base = (viento_medio
                       + amp_estacional * np.sin(2 * np.pi * (dia - 80) / 365))
        obs = viento_base + np.random.normal(0, ruido_obs, n)
        fcst = obs + sesgo_modelo + np.random.normal(0, ruido_fcst, n)

        df = pd.DataFrame({
            'date': fechas,
            'Observations': obs,
            'Forecasts': fcst
        })
        return df

    def calculate_persistence(self, days_persistence=1):
        """
        Añade columna de persistencia (por si se necesita comparar).
        """
        df = self.values.copy()
        df = df.sort_values('date')
        df['persistence'] = df['Observations'].shift(days_persistence)
        df = df.dropna(subset=['persistence']).reset_index(drop=True)
        return df


# ============================================================
# FUNCIONES DE LA PRÁCTICA 8
# ============================================================

def CrearDatos(tipo="Horario", xmedia=0.0, xsigma=1.0):
    if tipo.upper() == "HORARIO":
        NF = 8760
        fq = '1H'
    else:
        NF = 365
        fq = '1D'
    fechas = pd.date_range('2014-01-01', periods=NF, freq=fq)
    df = pd.DataFrame(
        xmedia + xsigma * np.random.randn(NF, 3),
        columns=['Observations', 'Forecasts', 'Error'],
        index=fechas
    )
    df['Error'] = df['Forecasts'] - df['Observations']
    return df


def MostrarScatterPlot(ds, umbral=None, titulo='Scatter Plot'):
    g = Grafico(ds.df if hasattr(ds, 'df') else ds)
    g.scatter(umbral, titulo=titulo)


def MostrarBoxPlot(ds, titulo=None):
    g = Grafico(ds.df if hasattr(ds, 'df') else ds)
    g.box_plots(titulo)


def MostrarScoresCategoricos(ds, umbralExp, variable=None):
    print(f"\n--- Scores categóricos para {variable if variable else ''} ({umbralExp}) ---")
    cb = CategoricosBinarios(ds.df if hasattr(ds, 'df') else ds, umbralExp)
    print("\n  Matriz de contingencia \n ")
    cb.PrintContingencyMatrix()
    print("\n" + "-"*50 + "\n")
    pc = cb.proportion_correct()
    far = cb.calculate_far()
    hRate = cb.calculate_hit_rate()
    csi = cb.critical_success_index()
    odds = cb.odds_ratio()
    probFD = cb.calculate_prob_of_false_detection()
    biasCat = cb.calculate_bias_categorico()
    tss = cb.calculate_tss()
    fbi = cb.calculate_fbi()
    print(f" proportion correct      : ................. {pc:5.3f}")
    print(f" false alarm rate        : ................. {far:5.3f}")
    print(f" critical success index  : ..................{csi:5.3f}")
    print(f" odds ratio              : ..................{odds:5.2f}")
    print(f" prob of False Detection : ..................{probFD:5.3f}")
    print(f" bias categorico         : ..................{biasCat:5.2f}")
    print(f" hit rate                : ..................{hRate:5.3f}")
    print(f" tss                     : ..................{tss:5.3f}")
    print(f" fbi                     : ..................{fbi:5.2f}")
    print(" \n ****** FIN RESULTADOS SCORES ****** \n")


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
    umbrales = np.percentile(fcst, np.linspace(0, 100, 50))
    hitRates = []
    fAlarms = []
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