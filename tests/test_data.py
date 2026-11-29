import numpy as np
import pandas as pd
import pytest
from conftest import FLAT_SENSOR, STEP_SENSOR

from cmapss_rul import data, paths

UNITS = np.arange(1, 104)
SAMPLE_DIR = paths.REPO_ROOT / "data" / "sample"


def test_holdout_split_covers_whole_engines_once():
    fit, val = data.holdout_split(UNITS)
    assert len(val) == round(0.2 * len(UNITS))
    assert not set(fit) & set(val)
    np.testing.assert_array_equal(np.sort(np.concatenate([fit, val])), UNITS)


def test_holdout_split_depends_on_seed_not_on_input_order():
    shuffled = np.random.default_rng(0).permutation(UNITS)
    for a, b in zip(data.holdout_split(UNITS), data.holdout_split(shuffled), strict=True):
        np.testing.assert_array_equal(a, b)
    assert set(data.holdout_split(UNITS, seed=1)[1]) != set(data.holdout_split(UNITS)[1])


def test_engine_folds_are_a_partition():
    folds = data.engine_folds(UNITS, n_folds=5)
    assert len(folds) == 5
    assert max(map(len, folds)) - min(map(len, folds)) <= 1
    joined = np.concatenate(folds)
    assert len(joined) == len(set(joined))
    np.testing.assert_array_equal(np.sort(joined), UNITS)
    for a, b in zip(folds, data.engine_folds(UNITS[::-1], n_folds=5), strict=True):
        np.testing.assert_array_equal(a, b)


@pytest.fixture
def two_engines() -> pd.DataFrame:
    """Engine 1 has 3 cycles, engine 2 has 6; the input encodes engine and cycle."""
    unit = np.array([1] * 3 + [2] * 6)
    cycle = np.concatenate([np.arange(1, 4), np.arange(1, 7)])
    rul = np.concatenate([[2, 1, 0], [5, 4, 3, 2, 1, 0]])
    return pd.DataFrame({"unit": unit, "cycle": cycle, "a": 100 * unit + cycle, "RUL": rul})


def test_make_windows_pads_short_engines_with_their_first_row(two_engines):
    windows = data.make_windows(two_engines, ["a"], length=5)
    assert windows.x.shape == (3, 5, 1)
    assert windows.x.dtype == np.float32
    np.testing.assert_array_equal(windows.x[0, :, 0], [101, 101, 101, 102, 103])
    np.testing.assert_array_equal(windows.x[1, :, 0], [201, 202, 203, 204, 205])
    np.testing.assert_array_equal(windows.x[2, :, 0], [202, 203, 204, 205, 206])
    np.testing.assert_array_equal(windows.unit, [1, 2, 2])
    np.testing.assert_array_equal(windows.end, [2, 4, 5])
    np.testing.assert_array_equal(windows.y, [0, 1, 0])


def test_make_windows_last_only_and_without_labels(two_engines):
    windows = data.make_windows(two_engines.drop(columns="RUL"), ["a"], length=2, last_only=True)
    assert windows.y is None
    np.testing.assert_array_equal(windows.x[:, :, 0], [[102, 103], [205, 206]])
    np.testing.assert_array_equal(windows.end, [2, 5])


def test_truncated_windows_match_a_test_engine_of_that_length(two_engines):
    windows = data.truncated_windows(two_engines, ["a"], length=5, shortest=2)
    np.testing.assert_array_equal(windows.unit, [1, 1, 2, 2, 2])
    np.testing.assert_array_equal(windows.end, [1, 2, 1, 2, 3])
    np.testing.assert_array_equal(windows.y, [1, 0, 4, 3, 2])
    np.testing.assert_array_equal(windows.x[0, :, 0], [101, 101, 101, 101, 102])
    np.testing.assert_array_equal(windows.x[4, :, 0], [201, 201, 202, 203, 204])


@pytest.mark.parametrize("scaling", ["regime", "global"])
@pytest.mark.parametrize("name", ["FD001", "FD004"])
def test_prepare_uses_statistics_from_fit_units_only(make_subset, name, scaling):
    fit_units = np.array([1, 2])
    clean = make_subset(name)
    changed = make_subset(name)
    for frame, rows in (
        (changed.train, ~changed.train.unit.isin(fit_units)),
        (changed.test, changed.test.unit > 0),
    ):
        frame.loc[rows, data.SENSORS] = frame.loc[rows, data.SENSORS] * 50 + 1000
        frame.loc[rows, data.SETTINGS] += 0.4

    before = data.prepare(clean, fit_units, scaling)
    after = data.prepare(changed, fit_units, scaling)

    # The flat sensor varies on the other engines now and must still be dropped.
    assert FLAT_SENSOR not in after.inputs
    assert after.inputs == before.inputs
    kept = before.train.unit.isin(fit_units)
    pd.testing.assert_frame_equal(
        after.train.loc[kept, after.inputs], before.train.loc[kept, before.inputs]
    )
    others = after.train.loc[~kept, [s for s in after.inputs if s in data.SENSORS]]
    assert others.to_numpy().max() > 1.5
    # Using every engine gives another scaling, so the comparison above can detect a leak.
    everyone = data.prepare(changed, None, scaling)
    assert not np.allclose(everyone.train.loc[kept, "s2"], after.train.loc[kept, "s2"])


def test_regime_scaling_ranges_from_zero_to_one_inside_each_condition(make_subset):
    prepared = data.prepare(make_subset("FD004"))
    assert STEP_SENSOR not in prepared.inputs
    assert prepared.train.regime.nunique() == 6
    grouped = prepared.train.groupby("regime")[prepared.inputs]
    np.testing.assert_allclose(grouped.min(), 0, atol=1e-12)
    np.testing.assert_allclose(grouped.max(), 1, atol=1e-12)


def test_global_scaling_adds_settings_and_keeps_condition_steps(make_subset):
    prepared = data.prepare(make_subset("FD004"), scaling="global")
    assert prepared.inputs[:3] == data.SETTINGS
    assert STEP_SENSOR in prepared.inputs and FLAT_SENSOR not in prepared.inputs
    np.testing.assert_allclose(prepared.train[prepared.inputs].min(), 0, atol=1e-12)
    np.testing.assert_allclose(prepared.train[prepared.inputs].max(), 1, atol=1e-12)


def test_prepare_caps_labels_and_leaves_raw_data_alone(make_subset):
    raw = make_subset("FD001", train=(200, 60), test=(30, 40))
    original = raw.train.copy()
    prepared = data.prepare(raw)
    first = prepared.train[prepared.train.unit == 1].RUL.to_numpy()
    assert first[0] == data.RUL_CAP and first[-1] == 0
    assert first[-10] == 9
    np.testing.assert_array_equal(prepared.y_test, [20, data.RUL_CAP])
    pd.testing.assert_frame_equal(raw.train, original)


def test_prepare_rejects_unknown_scaling(make_subset):
    with pytest.raises(ValueError, match="unknown scaling"):
        data.prepare(make_subset("FD001"), scaling="robust")


@pytest.mark.parametrize("name", ["FD001", "FD004"])
def test_committed_sample(name):
    raw = data.load_raw(name, SAMPLE_DIR)
    assert raw.train.unit.unique().tolist() == [1, 2, 3]
    assert raw.test.unit.unique().tolist() == [1, 2, 3]
    assert len(raw.test_rul) == 3
    prepared = data.prepare(raw)
    assert len(prepared.inputs) == {"FD001": 14, "FD004": 15}[name]
    assert prepared.train.regime.nunique() == data.N_REGIMES[name]
    if name == "FD004":
        # One altitude per cluster: k-means found the six real flight conditions.
        for frame in (prepared.train, prepared.test):
            assert (frame.groupby("regime").os1.agg(np.ptp) < 1).all()
