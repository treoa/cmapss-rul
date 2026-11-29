import numpy as np
import pytest

from cmapss_rul.features import (
    EDGE,
    FEATURE_SETS,
    basic_features,
    recorded_features,
    rich_features,
    window_slope,
)

N, LENGTH, INPUTS = 4, 30, 3
SLOPES = np.array([0.5, -2.0, 0.0])


@pytest.fixture
def ramps() -> np.ndarray:
    """Windows whose inputs grow linearly with known slopes; the offset differs per window."""
    t = np.arange(LENGTH, dtype=np.float32)
    offsets = np.arange(N, dtype=np.float32)[:, None, None]
    return (offsets + t[None, :, None] * SLOPES[None, None, :]).astype(np.float32)


def test_slope_of_linear_ramp(ramps):
    slopes = window_slope(ramps)
    assert slopes.shape == (N, INPUTS)
    np.testing.assert_allclose(slopes, np.tile(SLOPES, (N, 1)), atol=1e-6)


def test_slope_matches_least_squares_fit():
    x = np.random.default_rng(0).normal(size=(1, 25, 2))
    expected = np.polyfit(np.arange(25), x[0], 1)[0]
    np.testing.assert_allclose(window_slope(x)[0], expected)


def test_basic_features(ramps):
    features = basic_features(ramps)
    assert features.shape == (N, 3 * INPUTS)
    mean, std, slope = np.split(features, 3, axis=1)
    middle = (LENGTH - 1) / 2
    np.testing.assert_allclose(mean[2], 2 + middle * SLOPES, rtol=1e-6)
    np.testing.assert_allclose(std[2], np.abs(SLOPES) * np.arange(LENGTH).std(), rtol=1e-6)
    np.testing.assert_allclose(slope[2], SLOPES, atol=1e-6)


def test_rich_features(ramps):
    features = rich_features(ramps)
    assert features.shape == (N, 8 * INPUTS)
    np.testing.assert_array_equal(features[:, : 3 * INPUTS], basic_features(ramps))
    low, high, last, tail, change = np.split(features[:, 3 * INPUTS :], 5, axis=1)
    end = (LENGTH - 1) * SLOPES
    np.testing.assert_allclose(low[0], np.minimum(0, end), atol=1e-6)
    np.testing.assert_allclose(high[0], np.maximum(0, end), atol=1e-6)
    np.testing.assert_allclose(last[0], end, atol=1e-6)
    np.testing.assert_allclose(tail[0], end - (EDGE - 1) / 2 * SLOPES, rtol=1e-6)
    np.testing.assert_allclose(change[0], (LENGTH - EDGE) * SLOPES, rtol=1e-6)


def test_recorded_features_ignore_front_padding(ramps):
    padded = ramps.copy()
    padded[0, :12] = padded[0, 12]
    recorded = np.array([LENGTH - 12] + [LENGTH] * (N - 1))
    features = recorded_features(padded, recorded)
    np.testing.assert_allclose(features[0], basic_features(ramps[:1, 12:])[0], rtol=1e-6)
    np.testing.assert_array_equal(features[1:], basic_features(ramps)[1:])


def test_feature_set_names():
    assert FEATURE_SETS == {"basic": basic_features, "rich": rich_features}
