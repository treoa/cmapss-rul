import math

import numpy as np
import pytest

from cmapss_rul.metrics import evaluate, mae, nasa_score, paired_bootstrap, rmse

Y = np.array([10.0, 20.0, 30.0])
P = np.array([12.0, 17.0, 30.0])


def test_rmse_and_mae():
    assert rmse(Y, P) == pytest.approx(math.sqrt(13 / 3))
    assert mae(Y, P) == pytest.approx(5 / 3)
    assert rmse(Y, Y) == mae(Y, Y) == 0.0


def test_nasa_score_hand_computed():
    # One prediction 13 cycles early and one 20 cycles late.
    score = nasa_score(np.array([100.0, 50.0]), np.array([87.0, 70.0]))
    assert score == pytest.approx((math.e - 1) + (math.e**2 - 1))
    assert nasa_score(Y, Y) == 0.0


def test_nasa_score_penalises_late_more_than_early():
    y = np.array([60.0])
    assert nasa_score(y, y + 15) > nasa_score(y, y - 15) > 0


def test_evaluate_collects_all_three():
    assert evaluate(Y, P) == {"RMSE": rmse(Y, P), "MAE": mae(Y, P), "NASA": nasa_score(Y, P)}


@pytest.fixture
def predictions() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(1)
    y = rng.uniform(0, 125, 60)
    baseline = y + rng.normal(0, 20, (3, 60))
    challenger = y + rng.normal(0, 10, (3, 60))
    return y, baseline, challenger


def test_bootstrap_is_deterministic(predictions):
    first = paired_bootstrap(*predictions, n_resamples=500)
    assert paired_bootstrap(*predictions, n_resamples=500) == first
    assert paired_bootstrap(*predictions, n_resamples=500, seed=1) != first


def test_bootstrap_sign(predictions):
    y, baseline, challenger = predictions
    better = paired_bootstrap(y, baseline, challenger, n_resamples=500)
    worse = paired_bootstrap(y, challenger, baseline, n_resamples=500)
    assert 0 < better["low"] <= better["gain"] <= better["high"]
    assert better["p_better"] == 1.0
    assert worse["gain"] < 0 and worse["high"] < 0
    assert worse["p_better"] == 0.0


def test_bootstrap_gain_when_errors_are_halved(predictions):
    y, baseline, _ = predictions
    halved = y + (baseline - y) / 2
    result = paired_bootstrap(y, baseline, halved, n_resamples=200, margin=40)
    for key in ("gain", "low", "high"):
        assert result[key] == pytest.approx(50)
    assert result["p_margin"] == 1.0


def test_bootstrap_accepts_one_dimensional_predictions(predictions):
    y, baseline, _ = predictions
    result = paired_bootstrap(y, baseline[0], baseline[0], n_resamples=100)
    assert result["gain"] == result["low"] == result["high"] == 0.0
