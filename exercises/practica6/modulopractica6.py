# -*- coding: utf-8 -*-
"""
PRÁCTICA 6: Verificación categórica binaria y curva ROC.
Versión standalone Python 3
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

# ============================================================
# CLASE Score (ya conocida)
# ============================================================
class Score:
    def __init__(self, df):
        self.df = df
        self.fcst = df['Forecasts'].values if 'Forecasts' in df.columns else df['fcst'].values
        self.obs = df['Observations'].values if 'Observations' in df.columns else df['obs'].values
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


# ============================================================
# CLASE Grafico (ampliada con scatter con umbral y curva ROC)
# ============================================================
class Grafico:
    def __init__(self, df):
        self.df = df
        self.fcst = df['Forecasts'].values if 'Forecasts' in df.columns else df['fcst'].values
        self.obs = df['Observations'].values if 'Observations' in df.columns else df['obs'].values

    def scatter(self, umbral=None, titulo='Scatter Plot'):
        plt.figure(figsize=(6, 6))
        plt.scatter(self.obs, self.fcst, alpha=0.6, edgecolors='k')
        min_val = min(self.obs.min(), self.fcst.min())
        max_val = max(self.obs.max(), self.fcst.max())
        plt.plot([min_val, max_val], [min_val, max_val], 'r--', label='Perfecto')
        # Si se da un umbral, se dibujan líneas divisorias
        if umbral is not None:
            plt.axhline(y=umbral, color='green', linestyle='--', label=f'Umbral fcst={umbral}')
            plt.axvline(x=umbral, color='orange', linestyle='--', label=f'Umbral obs={umbral}')
        plt.xlabel('Observaciones')
        plt.ylabel('Predicciones')
        plt.title(titulo)
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.show()

    def box_plots(self, titulo=None):
        fig, axes = plt.subplots(1, 2, figsize=(10, 5))
        axes[0].boxplot(self.fcst)
        axes[0].set_title('Predicciones')
        axes[0].set_ylabel('Valor')
        axes[0].grid(alpha=0.3)
        axes[1].boxplot(self.obs)
        axes[1].set_title('Observaciones')
        axes[1].set_ylabel('Valor')
        axes[1].grid(alpha=0.3)
        if titulo:
            plt.suptitle(titulo)
        plt.tight_layout()
        plt.show()

    @staticmethod
    def roc_plot(hitRate, fAlarm, titulo='Curva ROC'):
        """
        hitRate: array de hit rate (TPR) para cada umbral
        fAlarm: array de false alarm rate (FPR) para cada umbral
        """
        plt.figure(figsize=(6, 6))
        plt.plot(fAlarm, hitRate, 'b-', linewidth=2, label='ROC')
        plt.plot([0, 1], [0, 1], 'r--', label='Sin skill (azar)')
        plt.xlabel('False Alarm Rate (FAR)')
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
    """
    Calcula índices de verificación categórica binaria a partir de un DataFrame
    y una expresión de umbral, p.ej. '>5.0' o '<2.0'.
    """
    def __init__(self, df, umbralExp):
        self.df = df
        # Columnas: se admiten 'Forecasts'/'Observations' o 'fcst'/'obs'
        fcst_col = 'Forecasts' if 'Forecasts' in df.columns else 'fcst'
        obs_col = 'Observations' if 'Observations' in df.columns else 'obs'
        self.fcst = df[fcst_col].values
        self.obs = df[obs_col].values
        # Extraer operador y valor del umbralExp, ej. '>5.0'
        import re
        match = re.match(r'([<>=!]+)\s*([-\d.]+)', umbralExp)
        if not match:
            raise ValueError("umbralExp debe ser como '>5.0' o '<3.0'")
        self.op = match.group(1)
        self.threshold = float(match.group(2))
        # Construir máscaras booleanas
        self.fcst_bin = self._aplicar_op(self.fcst)
        self.obs_bin = self._aplicar_op(self.obs)
        # Tabla de contingencia
        self.A = np.sum(self.fcst_bin & self.obs_bin)       # hits
        self.B = np.sum(self.fcst_bin & ~self.obs_bin)      # falsas alarmas
        self.C = np.sum(~self.fcst_bin & self.obs_bin)      # fallos
        self.D = np.sum(~self.fcst_bin & ~self.obs_bin)     # rechazos correctos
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
        print(f"Predicción SI       {self.A:5d}            {self.B:5d}")
        print(f"Predicción NO       {self.C:5d}            {self.D:5d}")
        print(f"\nTotal de eventos: {self.N}")

    def proportion_correct(self):
        """Proporción correcta (PC) = (A+D)/N"""
        return (self.A + self.D) / self.N

    def calculate_hit_rate(self):
        """Hit Rate (TPR, sensibilidad) = A/(A+C)"""
        return self.A / (self.A + self.C) if (self.A + self.C) > 0 else np.nan

    def calculate_far(self):
        """False Alarm Rate (FAR) = B/(B+D)  (¡ojo! no confundir con False Alarm Ratio = B/(A+B))"""
        return self.B / (self.B + self.D) if (self.B + self.D) > 0 else np.nan

    def critical_success_index(self):
        """CSI = A/(A+B+C)"""
        denom = self.A + self.B + self.C
        return self.A / denom if denom > 0 else np.nan

    def odds_ratio(self):
        """Odds Ratio = (A*D)/(B*C)"""
        num = self.A * self.D
        denom = self.B * self.C
        return num / denom if denom > 0 else np.nan

    def calculate_prob_of_false_detection(self):
        """Probability of False Detection (POFD) = B/(B+D) (igual a FAR en esta definición)"""
        return self.calculate_far()

    def calculate_bias_categorico(self):
        """Bias categórico = (A+B)/(A+C)"""
        denom = self.A + self.C
        return (self.A + self.B) / denom if denom > 0 else np.nan

    def calculate_tss(self):
        """True Skill Statistic (TSS) = TPR - FPR = A/(A+C) - B/(B+D)"""
        return self.calculate_hit_rate() - self.calculate_far()

    def calculate_fbi(self):
        """Frequency Bias Index (FBI) = (A+B)/(A+C) (idéntico al bias categórico)"""
        return self.calculate_bias_categorico()


# ============================================================
# FUNCIONES DE LA PRÁCTICA 6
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


def MostrarScatterPlot(ds, umbral=None):
    g = Grafico(ds.df if hasattr(ds, 'df') else ds)
    g.scatter(umbral, titulo=f'Scatter con umbral {umbral}' if umbral else 'Scatter Plot')


def MostrarBoxPlot(ds, titulo=None):
    g = Grafico(ds.df if hasattr(ds, 'df') else ds)
    g.box_plots(titulo)


def MostrarScoresCategoricos(ds, umbralExp, variable=None):
    print(" Scores categóricos   para {0}".format(variable))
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
    print(" proportion correct      : ................. {0:5.2f}".format(pc))
    print(" false alarm rate        : ................. {0:5.2f}".format(far))
    print(" critical success index  : ..................{0:5.2f}".format(csi))
    print(" odds ratio              : ..................{0:5.2f}".format(odds))
    print(" prob of False Detection : ..................{0:5.2f}".format(probFD))
    print(" bias categorico         : ..................{0:5.2f}".format(biasCat))
    print(" hit rate                : ..................{0:5.2f}".format(hRate))
    print(" tss                     : ..................{0:5.2f}".format(tss))
    print(" fbi                     : ..................{0:5.2f}".format(fbi))
    print(" \n ****** FIN RESULTADOS SCORES ****** \n")


def DibujarCurvaROC(ds, umbralExp):
    """
    Dibuja la curva ROC variando el umbral de decisión.
    """
    df = ds.df if hasattr(ds, 'df') else ds
    fcst_col = 'Forecasts' if 'Forecasts' in df.columns else 'fcst'
    obs_col = 'Observations' if 'Observations' in df.columns else 'obs'
    fcst = df[fcst_col].values
    obs = df[obs_col].values

    # Extraer el operador de umbralExp (solo para saber dirección: '>' o '<')
    import re
    match = re.match(r'([<>=!]+)', umbralExp)
    if not match:
        raise ValueError("umbralExp no válido")
    op = match.group(1)

    # Definir los umbrales a probar (percentiles de la predicción)
    umbrales = np.percentile(fcst, np.linspace(0, 100, 50))
    hitRates = []
    fAlarms = []

    for u in umbrales:
        if op in ('>', '>='):
            fcst_bin = fcst > u
        else:
            fcst_bin = fcst < u
        obs_bin = obs > u if op in ('>', '>=') else obs < u
        A = np.sum(fcst_bin & obs_bin)
        B = np.sum(fcst_bin & ~obs_bin)
        C = np.sum(~fcst_bin & obs_bin)
        D = np.sum(~fcst_bin & ~obs_bin)
        TPR = A / (A + C) if (A + C) > 0 else 0
        FPR = B / (B + D) if (B + D) > 0 else 0
        hitRates.append(TPR)
        fAlarms.append(FPR)

    hitRates = np.array(hitRates)
    fAlarms = np.array(fAlarms)
    Grafico.roc_plot(hitRates, fAlarms)


# ============================================================
# DataSet simulado
# ============================================================
class DataSet:
    def __init__(self, df):
        self.df = df