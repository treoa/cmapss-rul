"""Fitting routines for the networks and for XGBoost."""

import copy
from collections.abc import Callable

import numpy as np
import torch
import xgboost as xgb
from torch import nn

from .data import RUL_CAP
from .metrics import rmse


def predict(net: nn.Module, x: np.ndarray, batch_size: int = 2048) -> np.ndarray:
    """Predicted RUL in cycles, clipped to the label range."""
    net.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(x), batch_size):
            out.append(net(torch.from_numpy(x[i : i + batch_size])).numpy())
    return np.clip(np.concatenate(out) * RUL_CAP, 0, RUL_CAP)


def train_network(
    build: Callable[[], nn.Module],
    x_fit: np.ndarray,
    y_fit: np.ndarray,
    x_stop: np.ndarray,
    y_stop: np.ndarray,
    seed: int,
    lr: float = 1e-3,
    batch_size: int = 256,
    weight_decay: float = 0.0,
    max_epochs: int = 100,
    patience: int = 15,
) -> tuple[nn.Module, int, list[float]]:
    """Train with Adam and keep the weights of the epoch with the lowest stopping-set RMSE.

    ``build`` is called after seeding so that the initial weights depend only on ``seed``.
    The network learns RUL divided by the cap. The learning rate is halved after 4 epochs
    without improvement and training ends after ``patience`` such epochs.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    net = build()
    optimiser = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimiser, factor=0.5, patience=4)
    loss_fn = nn.MSELoss()
    inputs, targets = torch.from_numpy(x_fit), torch.from_numpy(y_fit / RUL_CAP)
    shuffler = torch.Generator().manual_seed(seed)
    best, best_state, best_epoch, waited, history = float("inf"), None, 0, 0, []
    for epoch in range(1, max_epochs + 1):
        net.train()
        order = torch.randperm(len(inputs), generator=shuffler)
        for i in range(0, len(order), batch_size):
            index = order[i : i + batch_size]
            optimiser.zero_grad()
            loss_fn(net(inputs[index]), targets[index]).backward()
            optimiser.step()
        score = rmse(y_stop, predict(net, x_stop))
        history.append(score)
        scheduler.step(score)
        if score < best - 1e-3:
            best, best_state = score, copy.deepcopy(net.state_dict())
            best_epoch, waited = epoch, 0
        else:
            waited += 1
            if waited >= patience:
                break
    net.load_state_dict(best_state)
    return net, best_epoch, history


def fit_xgboost(
    f_fit: np.ndarray,
    y_fit: np.ndarray,
    f_stop: np.ndarray,
    y_stop: np.ndarray,
    params: dict,
    seed: int,
    max_trees: int = 3000,
    patience: int = 50,
) -> xgb.XGBRegressor:
    """Boost until the stopping-set RMSE has not improved for ``patience`` trees."""
    model = xgb.XGBRegressor(
        n_estimators=max_trees,
        max_depth=params["max_depth"],
        learning_rate=params["learning_rate"],
        subsample=params["subsample"],
        colsample_bytree=params["colsample_bytree"],
        min_child_weight=params["min_child_weight"],
        reg_lambda=params["reg_lambda"],
        random_state=seed,
        early_stopping_rounds=patience,
        eval_metric="rmse",
        n_jobs=1,
    )
    model.fit(f_fit, y_fit, eval_set=[(f_stop, y_stop)], verbose=False)
    return model
