import numpy as np

from src.evaluation.metrics import scores
from src.solar_sizing.pv import kwp, n_star, pv_error
from src.statistical_analysis.bootstrap import cluster_boot, paired_boot, wilson


def test_scores():
    s = scores([1, 2, 3], [2, 2, 2])
    assert np.isclose(s.MAE_kwh, 2 / 3) and np.isclose(s.Bias_pct, 0) and np.isclose(s.RMSE_kwh, np.sqrt(2 / 3))


def test_kwp_formula():
    # 345 kWh/day, PUE 1.4, 5.93 sun hours, PR 0.8 -> 101.8 kWp
    assert round(kwp(345, 1.4, 5.93, 0.8), 1) == 101.8


def test_pv_error_zero_for_perfect_estimate():
    true = np.arange(1, 11, dtype=float)
    picks = np.random.default_rng(0).integers(0, 10, size=(5, 3, 4))
    e, et, ep = pv_error(true, true[None, :], picks)
    assert np.allclose(e, 0)


def test_n_star():
    assert n_star([1, 2, 5], [50, 96, 99]) == 2
    assert np.isnan(n_star([1, 2, 5], [50, 96, 90]))


def test_bootstraps_and_wilson():
    rng = np.random.default_rng(0)
    a, b = rng.random(200), rng.random(200) + 0.5
    d, lo, hi = paired_boot(a, b, 500, 0)
    assert lo < d < hi < 0
    d2, lo2, hi2 = cluster_boot(a, b, np.repeat(np.arange(20), 10), 500, 0)
    assert np.isclose(d, d2) and hi2 < 0
    lo3, hi3 = wilson(95, 100)
    assert 0.88 < lo3 < 0.95 < hi3 < 0.99
