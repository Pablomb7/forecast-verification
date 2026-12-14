"""Verification figures. Every function saves to a file and returns its path."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def _save(fig, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def scatter(forecast, observed, path, units="", threshold=None):
    f, o = np.asarray(forecast, float), np.asarray(observed, float)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(o, f, s=8, alpha=0.35, edgecolors="none")
    lo, hi = np.nanmin([o.min(), f.min()]), np.nanmax([o.max(), f.max()])
    ax.plot([lo, hi], [lo, hi], "k--", lw=1, label="perfect forecast")
    if threshold is not None:
        ax.axvline(threshold, color="tab:orange", lw=1, label=f"threshold {threshold}")
        ax.axhline(threshold, color="tab:orange", lw=1)
    ax.set(xlabel=f"Observed {units}", ylabel=f"Forecast {units}", title="Forecast vs observed")
    ax.legend(frameon=False)
    return _save(fig, path)


def rolling_error(dates, forecast, observed, path, windows=(30, 90), units=""):
    s = pd.Series(
        np.asarray(forecast, float) - np.asarray(observed, float), index=pd.to_datetime(dates)
    )
    fig, ax = plt.subplots(figsize=(9, 3.5))
    ax.plot(s.index, s.values, color="0.8", lw=0.8, label="daily error")
    for w in windows:
        ax.plot(s.index, s.rolling(w, center=True).mean(), lw=2, label=f"{w}-day mean bias")
    ax.axhline(0, color="k", lw=0.8)
    ax.set(ylabel=f"Forecast - observed {units}", title="Bias over time")
    ax.legend(frameon=False, ncol=3)
    return _save(fig, path)


def score_comparison(table: pd.DataFrame, path, metrics=("MAE", "RMSE")):
    fig, axes = plt.subplots(1, len(metrics), figsize=(4 * len(metrics), 3.5))
    for ax, m in zip(np.atleast_1d(axes), metrics, strict=True):
        ax.bar(table.index, table[m], color=["tab:blue", "0.6", "0.8"][: len(table)])
        ax.set(title=m)
        for i, v in enumerate(table[m]):
            ax.text(i, v, f"{v:.2f}", ha="center", va="bottom")
    return _save(fig, path)


def categorical_by_threshold(table: pd.DataFrame, path, scores=("POD", "FAR", "CSI", "TSS")):
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for s in scores:
        ax.plot(table.index, table[s], marker="o", label=s)
    ax.set(
        xscale="log",
        xlabel="Event threshold",
        ylabel="Score",
        ylim=(0, 1),
        title="Categorical scores by threshold",
    )
    ax.legend(frameon=False, ncol=len(scores))
    return _save(fig, path)


def roc(pofd, pod, path):
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    ax.plot(np.r_[1, pofd, 0], np.r_[1, pod, 0], marker="o")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="no skill")
    ax.set(xlabel="POFD (false alarm rate)", ylabel="POD (hit rate)", title="ROC curve")
    ax.legend(frameon=False)
    return _save(fig, path)
