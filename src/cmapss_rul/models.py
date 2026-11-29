"""Sequence regressors. Module names match the saved checkpoints."""

import torch
from torch import nn


class LSTMRegressor(nn.Module):
    """Stacked LSTM; RUL is read from the hidden state after the last cycle."""

    def __init__(self, n_inputs: int, hidden: int, dropout: float, layers: int = 2):
        super().__init__()
        between = dropout if layers > 1 else 0.0
        self.lstm = nn.LSTM(n_inputs, hidden, num_layers=layers, dropout=between, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.head(self.drop(out[:, -1])).squeeze(-1)


class TransformerRegressor(nn.Module):
    """Pre-norm Transformer encoder with learned positions; RUL is read from the last cycle."""

    def __init__(
        self,
        n_inputs: int,
        width: int,
        window: int,
        dropout: float = 0.1,
        heads: int = 4,
        layers: int = 2,
    ):
        super().__init__()
        self.inp = nn.Linear(n_inputs, width)
        self.pos = nn.Parameter(torch.zeros(1, window, width))
        nn.init.normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(
            width,
            heads,
            dim_feedforward=4 * width,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.enc(self.inp(x) + self.pos)
        return self.head(self.norm(z[:, -1])).squeeze(-1)


def build_network(model: str, params: dict, n_inputs: int) -> nn.Module:
    if model == "LSTM":
        return LSTMRegressor(n_inputs, params["hidden"], params["dropout"], params.get("layers", 2))
    if model == "Transformer":
        return TransformerRegressor(
            n_inputs,
            params["width"],
            params["window"],
            params.get("dropout", 0.1),
            params.get("heads", 4),
            params.get("layers", 2),
        )
    raise ValueError(f"unknown network {model!r}")


def count_parameters(net: nn.Module) -> int:
    return sum(p.numel() for p in net.parameters())
