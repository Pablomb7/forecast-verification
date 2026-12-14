"""Scores for continuous variables (temperature, wind speed, precipitation amount).

All functions take a forecast and an observation array of the same length; pairs where
either value is NaN are dropped.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from ._validate import pair


def bias(forecast: ArrayLike, observed: ArrayLike) -> float:
    """Mean error, forecast minus observation. Positive means the model over-forecasts."""
    f, o = pair(forecast, observed)
    return float(np.mean(f - o))


def mae(forecast: ArrayLike, observed: ArrayLike) -> float:
    """Mean absolute error."""
    f, o = pair(forecast, observed)
    return float(np.mean(np.abs(f - o)))


def mse(forecast: ArrayLike, observed: ArrayLike) -> float:
    """Mean squared error."""
    f, o = pair(forecast, observed)
    return float(np.mean((f - o) ** 2))


def rmse(forecast: ArrayLike, observed: ArrayLike) -> float:
    """Root mean squared error: penalises large errors more than the MAE."""
    return float(np.sqrt(mse(forecast, observed)))


def nmae(forecast: ArrayLike, observed: ArrayLike) -> float:
    """MAE normalised by the mean absolute observation."""
    f, o = pair(forecast, observed)
    scale = np.mean(np.abs(o))
    return float(np.mean(np.abs(f - o)) / scale) if scale > 0 else float("nan")


def pearson_r(forecast: ArrayLike, observed: ArrayLike) -> float:
    """Pearson correlation between forecast and observation."""
    f, o = pair(forecast, observed)
    if f.std() == 0 or o.std() == 0:
        return float("nan")
    return float(np.corrcoef(f, o)[0, 1])


def skill_score(score_forecast: float, score_reference: float, perfect: float = 0.0) -> float:
    """Generic skill score: improvement over a reference forecast.

    1 is perfect, 0 is no better than the reference, negative is worse. With MSE and a
    persistence or climatology reference this is the usual MSE skill score.
    """
    denom = score_reference - perfect
    if denom == 0:
        return float("nan")
    return float((score_forecast - score_reference) / (perfect - score_reference))
