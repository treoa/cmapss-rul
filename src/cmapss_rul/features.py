"""Hand-made window features for the tree model."""

import numpy as np

# Number of cycles averaged at each end of the window by the "rich" feature set.
EDGE = 10


def window_slope(x: np.ndarray) -> np.ndarray:
    """Least-squares slope of every input over time, for windows shaped (n, length, inputs)."""
    t = np.arange(x.shape[1]) - (x.shape[1] - 1) / 2
    centred = x - x.mean(axis=1, keepdims=True)
    return (t[None, :, None] * centred).sum(axis=1) / (t**2).sum()


def basic_features(x: np.ndarray) -> np.ndarray:
    """Mean, standard deviation and slope of each input."""
    return np.concatenate([x.mean(1), x.std(1), window_slope(x)], axis=1)


def rich_features(x: np.ndarray) -> np.ndarray:
    """Basic features plus extremes, the last value and the change between the two window ends."""
    head = x[:, :EDGE].mean(axis=1)
    tail = x[:, -EDGE:].mean(axis=1)
    return np.concatenate(
        [basic_features(x), x.min(1), x.max(1), x[:, -1], tail, tail - head], axis=1
    )


def recorded_features(x: np.ndarray, recorded: np.ndarray) -> np.ndarray:
    """Basic features over the last ``recorded[i]`` rows of window ``i``, ignoring front padding."""
    out = basic_features(x)
    for n in np.unique(recorded[recorded < x.shape[1]]):
        rows = recorded == n
        out[rows] = basic_features(x[rows, -n:])
    return out


FEATURE_SETS = {"basic": basic_features, "rich": rich_features}
