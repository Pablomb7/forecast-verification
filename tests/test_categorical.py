import numpy as np
import pytest

from fcverif import ContingencyTable
from fcverif.categorical import roc_points


@pytest.fixture
def table():
    # Finley-style example: a=28, b=72, c=23, d=2680
    return ContingencyTable(a=28, b=72, c=23, d=2680)


def test_scores(table):
    assert table.pod() == pytest.approx(28 / 51)
    assert table.far() == pytest.approx(72 / 100)  # false alarm RATIO
    assert table.pofd() == pytest.approx(72 / 2752)  # false alarm RATE
    assert table.csi() == pytest.approx(28 / 123)
    assert table.frequency_bias() == pytest.approx(100 / 51)
    assert table.tss() == pytest.approx(28 / 51 - 72 / 2752)


def test_far_and_pofd_are_different(table):
    assert table.far() != pytest.approx(table.pofd())


def test_from_threshold_and_expression():
    f = [0, 2, 3, 0, 5]
    o = [0, 1, 4, 2, 0]
    t = ContingencyTable.from_threshold(f, o, 1.0, ">=")
    assert (t.a, t.b, t.c, t.d) == (2, 1, 1, 1)
    assert ContingencyTable.from_expression(f, o, ">=1") == t
    with pytest.raises(ValueError):
        ContingencyTable.from_expression(f, o, "about 1")


def test_hss_random_forecast_is_near_zero():
    rng = np.random.default_rng(0)
    o = rng.random(20000) > 0.7
    f = rng.random(20000) > 0.7
    t = ContingencyTable.from_threshold(f.astype(float), o.astype(float), 0.5, ">")
    assert abs(t.hss()) < 0.03


def test_roc_points_are_monotonic():
    rng = np.random.default_rng(1)
    o = rng.gamma(0.5, 4, 2000)
    f = o + rng.normal(0, 2, 2000)
    pofd, pod = roc_points(f, o, 1.0, np.linspace(0, 20, 21))
    assert np.all(np.diff(pod) <= 1e-12) and np.all(np.diff(pofd) <= 1e-12)
