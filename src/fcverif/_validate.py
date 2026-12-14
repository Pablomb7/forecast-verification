"""Input checks shared by every metric."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike


def pair(forecast: ArrayLike, observed: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    """Return forecast and observation as float arrays with NaN pairs removed."""
    f = np.asarray(forecast, dtype=float).ravel()
    o = np.asarray(observed, dtype=float).ravel()
    if f.shape != o.shape:
        raise ValueError(f"forecast and observed differ in length: {f.size} vs {o.size}")
    keep = np.isfinite(f) & np.isfinite(o)
    if not keep.any():
        raise ValueError("no valid forecast-observation pairs")
    return f[keep], o[keep]
