"""Reference forecasts. A model is only useful if it beats these."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike


def persistence(observed: ArrayLike, lag: int = 1) -> np.ndarray:
    """Tomorrow will be like today: the observation ``lag`` steps earlier (NaN at the start)."""
    o = np.asarray(observed, dtype=float)
    if lag < 1:
        raise ValueError("lag must be at least 1")
    out = np.full_like(o, np.nan)
    out[lag:] = o[:-lag]
    return out


def climatology(observed: ArrayLike) -> np.ndarray:
    """The sample mean, forecast every time."""
    o = np.asarray(observed, dtype=float)
    return np.full_like(o, np.nanmean(o))
