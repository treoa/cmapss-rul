"""The Presentation 2 models shipped in ``results/checkpoints/presentation2``."""

from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
import xgboost as xgb
from torch import nn

from .data import RUL_CAP
from .features import basic_features
from .models import build_network
from .paths import RESULTS_DIR, load_config
from .tasks import full_params
from .train import predict

SHIPPED_DIR = RESULTS_DIR / "checkpoints" / "presentation2"
# Seed 42 is the only XGBoost model that was saved.
SEEDS = {"XGBoost": (42,), "LSTM": (42, 43, 44), "Transformer": (42, 43, 44)}


def checkpoint_path(dataset: str, model: str, seed: int) -> Path:
    folder, suffix = ("xgboost", "json") if model == "XGBoost" else ("networks", "pt")
    return SHIPPED_DIR / folder / f"{dataset}_{model}_seed{seed}.{suffix}"


def final_params(dataset: str, model: str) -> dict:
    """Every hyperparameter of the setting chosen in ``configs/final.yaml``."""
    return full_params(model, load_config("final")[dataset][model])


def load_network(dataset: str, model: str, seed: int, n_inputs: int) -> nn.Module:
    net = build_network(model, final_params(dataset, model), n_inputs)
    path = checkpoint_path(dataset, model, seed)
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return net.eval()


def load_xgboost(dataset: str, seed: int = 42) -> xgb.XGBRegressor:
    # torch, scikit-learn and XGBoost may each bring an OpenMP runtime (pip wheels on macOS),
    # and the parallel region that load_model opens by default then segfaults.
    with xgb.config_context(nthread=1):
        booster = xgb.XGBRegressor(n_jobs=1)
        booster.load_model(checkpoint_path(dataset, "XGBoost", seed))
    return booster


def load_predictor(
    dataset: str, model: str, seed: int, n_inputs: int
) -> Callable[[np.ndarray], np.ndarray]:
    """Function from windows shaped (n, length, inputs) to predicted RUL in cycles."""
    if model == "XGBoost":
        booster = load_xgboost(dataset, seed)
        return lambda x: np.clip(booster.predict(basic_features(x)), 0, RUL_CAP)
    net = load_network(dataset, model, seed, n_inputs)
    return lambda x: predict(net, x)
