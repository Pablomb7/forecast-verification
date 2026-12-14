import numpy as np
import pytest

from fcverif import bias, mae, nmae, pearson_r, rmse, skill_score


def test_known_values():
    f, o = [2, 4, 6], [1, 4, 8]
    assert bias(f, o) == pytest.approx(-1 / 3)
    assert mae(f, o) == pytest.approx(1.0)
    assert rmse(f, o) == pytest.approx(np.sqrt(5 / 3))
    assert nmae(f, o) == pytest.approx(1 / (13 / 3))


def test_nan_pairs_are_dropped():
    assert mae([1, np.nan, 3], [1, 2, 5]) == pytest.approx(1.0)


def test_perfect_forecast():
    x = np.arange(10.0)
    assert bias(x, x) == 0 and rmse(x, x) == 0 and pearson_r(x, x) == pytest.approx(1)


def test_length_mismatch_raises():
    with pytest.raises(ValueError):
        mae([1, 2], [1, 2, 3])


def test_skill_score():
    assert skill_score(0.0, 4.0) == 1.0  # perfect
    assert skill_score(4.0, 4.0) == 0.0  # same as reference
    assert skill_score(2.0, 4.0) == 0.5
    assert skill_score(8.0, 4.0) == -1.0  # worse than reference
