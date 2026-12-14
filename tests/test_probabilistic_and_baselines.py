import numpy as np
import pytest

from fcverif.baselines import climatology, persistence
from fcverif.probabilistic import brier_score, brier_skill_score, reliability_curve


def test_brier():
    assert brier_score([1, 0, 1], [1, 0, 1]) == 0
    assert brier_score([0.5, 0.5], [1, 0]) == pytest.approx(0.25)
    with pytest.raises(ValueError):
        brier_score([1.2], [1])


def test_brier_skill_of_climatology_is_zero():
    o = np.array([1, 0, 0, 1, 0])
    assert brier_skill_score(np.full(5, o.mean()), o) == pytest.approx(0)


def test_reliability_perfectly_calibrated():
    rng = np.random.default_rng(2)
    p = rng.random(50000)
    o = (rng.random(50000) < p).astype(float)
    mean_p, freq, _ = reliability_curve(p, o, bins=5)
    assert np.allclose(mean_p, freq, atol=0.02)


def test_baselines():
    o = np.array([1.0, 2.0, 3.0])
    assert np.isnan(persistence(o)[0]) and list(persistence(o)[1:]) == [1.0, 2.0]
    assert list(climatology(o)) == [2.0, 2.0, 2.0]
