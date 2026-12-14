"""Scores for yes/no events, such as "precipitation above 1 mm".

The 2x2 contingency table uses the usual notation::

                      observed yes   observed no
    forecast yes          a (hits)     b (false alarms)
    forecast no           c (misses)   d (correct negatives)

Note the two "false alarm" scores, often confused:

* false alarm ratio  FAR  = b / (a + b): share of forecast events that did not happen.
* false alarm rate   POFD = b / (b + d): share of non-events that were forecast.
"""

from __future__ import annotations

import operator
import re
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from ._validate import pair

_OPS: dict[str, Callable] = {
    ">": operator.gt,
    ">=": operator.ge,
    "<": operator.lt,
    "<=": operator.le,
}


def _ratio(num: float, den: float) -> float:
    return float(num / den) if den else float("nan")


@dataclass(frozen=True)
class ContingencyTable:
    a: int  # hits
    b: int  # false alarms
    c: int  # misses
    d: int  # correct negatives

    @classmethod
    def from_threshold(
        cls, forecast: ArrayLike, observed: ArrayLike, threshold: float, op: str = ">="
    ) -> ContingencyTable:
        """Build the table for the event ``value <op> threshold``."""
        if op not in _OPS:
            raise ValueError(f"operator must be one of {list(_OPS)}")
        f, o = pair(forecast, observed)
        fy, oy = _OPS[op](f, threshold), _OPS[op](o, threshold)
        return cls(
            a=int(np.sum(fy & oy)),
            b=int(np.sum(fy & ~oy)),
            c=int(np.sum(~fy & oy)),
            d=int(np.sum(~fy & ~oy)),
        )

    @classmethod
    def from_expression(cls, forecast: ArrayLike, observed: ArrayLike, expr: str):
        """Accept the exercises' notation, e.g. ``">0.1"`` or ``"<=5"``."""
        match = re.fullmatch(r"\s*(>=|<=|>|<)\s*(-?\d+(?:\.\d+)?)\s*", expr)
        if not match:
            raise ValueError(f"invalid threshold expression: {expr!r}")
        return cls.from_threshold(forecast, observed, float(match.group(2)), match.group(1))

    @property
    def n(self) -> int:
        return self.a + self.b + self.c + self.d

    def pod(self) -> float:
        """Probability of detection (hit rate)."""
        return _ratio(self.a, self.a + self.c)

    def far(self) -> float:
        """False alarm ratio."""
        return _ratio(self.b, self.a + self.b)

    def pofd(self) -> float:
        """Probability of false detection (false alarm rate)."""
        return _ratio(self.b, self.b + self.d)

    def csi(self) -> float:
        """Critical success index (threat score)."""
        return _ratio(self.a, self.a + self.b + self.c)

    def frequency_bias(self) -> float:
        """Forecast yes count over observed yes count. 1 is unbiased."""
        return _ratio(self.a + self.b, self.a + self.c)

    def proportion_correct(self) -> float:
        return _ratio(self.a + self.d, self.n)

    def tss(self) -> float:
        """True skill statistic (Hanssen-Kuipers): POD - POFD."""
        return self.pod() - self.pofd()

    def hss(self) -> float:
        """Heidke skill score: accuracy relative to random chance."""
        a, b, c, d, n = self.a, self.b, self.c, self.d, self.n
        expected = ((a + b) * (a + c) + (c + d) * (b + d)) / n if n else 0.0
        return _ratio(a + d - expected, n - expected)

    def odds_ratio(self) -> float:
        return _ratio(self.a * self.d, self.b * self.c)

    def scores(self) -> dict[str, float]:
        return {
            "POD": self.pod(),
            "FAR": self.far(),
            "POFD": self.pofd(),
            "CSI": self.csi(),
            "FBI": self.frequency_bias(),
            "PC": self.proportion_correct(),
            "TSS": self.tss(),
            "HSS": self.hss(),
        }


def roc_points(forecast: ArrayLike, observed: ArrayLike, event_threshold: float, thresholds):
    """POFD and POD of a forecast for one observed event, over several forecast thresholds."""
    f, o = pair(forecast, observed)
    event = o >= event_threshold
    pofd, pod = [], []
    for t in thresholds:
        warn = f >= t
        pod.append(_ratio(np.sum(warn & event), np.sum(event)))
        pofd.append(_ratio(np.sum(warn & ~event), np.sum(~event)))
    return np.array(pofd), np.array(pod)
