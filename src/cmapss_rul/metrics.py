"""Regression metrics, the C-MAPSS asymmetric score and a paired bootstrap."""

import numpy as np


def rmse(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(p, float) - np.asarray(y, float)) ** 2)))


def mae(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(p, float) - np.asarray(y, float))))


def nasa_score(y: np.ndarray, p: np.ndarray) -> float:
    """Sum of exponential penalties; late predictions (p > y) cost more than early ones.

    Constants 13 (early) and 10 (late) follow Saxena et al., PHM 2008.
    """
    d = np.asarray(p, float) - np.asarray(y, float)
    return float(np.sum(np.where(d < 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1)))


def evaluate(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    return {"RMSE": rmse(y, p), "MAE": mae(y, p), "NASA": nasa_score(y, p)}


def paired_bootstrap(
    y: np.ndarray,
    baseline: np.ndarray,
    challenger: np.ndarray,
    n_resamples: int = 10_000,
    seed: int = 0,
    margin: float = 15.0,
) -> dict[str, float]:
    """Percentage RMSE reduction of ``challenger`` over ``baseline`` with a 95% interval.

    Predictions are shaped (seeds, engines). Each resample draws test engines with replacement,
    applies the same draw to both models and averages the per-seed RMSE.
    """
    y = np.asarray(y, float)
    baseline, challenger = np.atleast_2d(baseline), np.atleast_2d(challenger)
    draws = np.random.default_rng(seed).integers(0, len(y), size=(n_resamples, len(y)))

    def mean_rmse(pred: np.ndarray, index: np.ndarray) -> np.ndarray:
        return np.sqrt(((pred[:, index] - y[index]) ** 2).mean(axis=-1)).mean(axis=0)

    base, other = mean_rmse(baseline, draws), mean_rmse(challenger, draws)
    gain = 100 * (base - other) / base
    everyone = np.arange(len(y))
    point = 100 * (1 - mean_rmse(challenger, everyone) / mean_rmse(baseline, everyone))
    low, high = np.percentile(gain, [2.5, 97.5])
    return {
        "gain": float(point),
        "low": float(low),
        "high": float(high),
        "p_better": float((gain > 0).mean()),
        "p_margin": float((gain >= margin).mean()),
    }
