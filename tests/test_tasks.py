from itertools import combinations

import numpy as np
import pytest

from cmapss_rul import tasks
from cmapss_rul.paths import load_config

UNITS = np.arange(1, 250)


def make_task(**options) -> tasks.Task:
    params = tasks.full_params("LSTM", {"window": 30, "hidden": 32})
    return tasks.Task("FD004", "LSTM", params, 49, **options)


def assert_disjoint(*groups: np.ndarray) -> None:
    for a, b in combinations(groups, 2):
        assert not set(a) & set(b)


def test_holdout_split():
    engines = tasks.split_engines(make_task(), UNITS)
    # One validation set serves both for early stopping and for scoring.
    np.testing.assert_array_equal(engines["stop"], engines["score"])
    assert_disjoint(engines["fit"], engines["stop"])
    np.testing.assert_array_equal(np.sort(np.r_[engines["fit"], engines["stop"]]), UNITS)
    assert engines["prep"] is None


@pytest.mark.parametrize("draw", [42, 43, 44])
def test_matched_size_split(draw):
    everyone = tasks.split_engines(make_task(), UNITS)
    engines = tasks.split_engines(make_task(n_fit=80, draw=draw), UNITS)
    assert len(engines["fit"]) == len(set(engines["fit"])) == 80
    assert set(engines["fit"]) <= set(everyone["fit"])
    np.testing.assert_array_equal(engines["score"], everyone["score"])
    np.testing.assert_array_equal(engines["stop"], engines["score"])
    assert_disjoint(engines["fit"], engines["stop"])
    assert set(engines["prep"]) == set(engines["fit"]) | set(engines["stop"])


def test_matched_size_draws_differ():
    first, second = (
        set(tasks.split_engines(make_task(n_fit=80, draw=d), UNITS)["fit"]) for d in (42, 43)
    )
    assert first != second


def test_cross_validation_splits():
    folds = load_config("base")["cv"]["folds"]
    scored = []
    for fold in range(folds):
        engines = tasks.split_engines(make_task(split="cv", fold=fold), UNITS)
        fit, stop, score = engines["fit"], engines["stop"], engines["score"]
        assert_disjoint(fit, stop, score)
        np.testing.assert_array_equal(np.sort(np.r_[fit, stop, score]), UNITS)
        assert set(engines["prep"]) == set(fit) | set(stop)
        scored.extend(score)
    np.testing.assert_array_equal(np.sort(scored), UNITS)


def test_task_id_ignores_parameter_order():
    params = tasks.full_params("LSTM", {"window": 30, "hidden": 32})
    reordered = dict(reversed(list(params.items())))
    assert tasks.Task("FD001", "LSTM", params, 39).task_id == (
        tasks.Task("FD001", "LSTM", reordered, 39).task_id
    )
    assert make_task().task_id != make_task(seed=43).task_id
