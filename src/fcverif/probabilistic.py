"""Scores for probability forecasts of a yes/no event."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from ._validate import pair


def brier_score(probability: ArrayLike, outcome: ArrayLike) -> float:
    """Mean squared error of probabilities in [0, 1] against outcomes 0 or 1."""
    p, o = pair(probability, outcome)
    if (p < 0).any() or (p > 1).any():
        raise ValueError("probabilities must be in [0, 1]")
    if not np.isin(o, (0, 1)).all():
        raise ValueError("outcomes must be 0 or 1")
    return float(np.mean((p - o) ** 2))


def brier_skill_score(probability: ArrayLike, outcome: ArrayLike) -> float:
    """Brier skill score against the sample climatology (always forecasting the base rate)."""
    p, o = pair(probability, outcome)
    reference = brier_score(np.full_like(o, o.mean()), o)
    return float(1 - brier_score(p, o) / reference) if reference else float("nan")


def reliability_curve(probability: ArrayLike, outcome: ArrayLike, bins: int = 10):
    """Mean forecast probability, observed frequency and count for each probability bin."""
    p, o = pair(probability, outcome)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    mean_p, freq, count = [], [], []
    for k in range(bins):
        sel = idx == k
        count.append(int(sel.sum()))
        mean_p.append(float(p[sel].mean()) if sel.any() else float("nan"))
        freq.append(float(o[sel].mean()) if sel.any() else float("nan"))
    return np.array(mean_p), np.array(freq), np.array(count)
