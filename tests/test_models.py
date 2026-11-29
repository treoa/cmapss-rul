import json

import pytest
import torch

from cmapss_rul import checkpoints
from cmapss_rul.models import build_network, count_parameters
from cmapss_rul.paths import RESULTS_DIR

DATASETS = ("FD001", "FD004")
NETWORKS = ("LSTM", "Transformer")
N_INPUTS = {"FD001": 14, "FD004": 15}
# The weight whose second dimension is the number of inputs.
INPUT_WEIGHT = {"LSTM": "lstm.weight_ih_l0", "Transformer": "inp.weight"}


@pytest.mark.parametrize(
    "model, params",
    [
        ("LSTM", {"hidden": 8, "dropout": 0.3}),
        ("LSTM", {"hidden": 8, "dropout": 0.3, "layers": 1}),
        ("Transformer", {"width": 8, "window": 12}),
        ("Transformer", {"width": 8, "window": 12, "layers": 3, "heads": 2}),
    ],
)
def test_forward_gives_one_value_per_window(model, params):
    net = build_network(model, params, n_inputs=5)
    assert net(torch.randn(7, 12, 5)).shape == (7,)


def test_unknown_network():
    with pytest.raises(ValueError, match="unknown network"):
        build_network("GRU", {}, 5)


def test_all_checkpoints_are_shipped():
    expected = {
        checkpoints.checkpoint_path(ds, model, seed)
        for ds in DATASETS
        for model, seeds in checkpoints.SEEDS.items()
        for seed in seeds
    }
    assert set(checkpoints.SHIPPED_DIR.glob("*/*")) == expected


@pytest.mark.parametrize("seed", [42, 43, 44])
@pytest.mark.parametrize("model", NETWORKS)
@pytest.mark.parametrize("ds", DATASETS)
def test_network_checkpoint_matches_final_config(ds, model, seed):
    path = checkpoints.checkpoint_path(ds, model, seed)
    state = torch.load(path, map_location="cpu", weights_only=True)
    n_inputs = state[INPUT_WEIGHT[model]].shape[1]
    assert n_inputs == N_INPUTS[ds]
    net = build_network(model, checkpoints.final_params(ds, model), n_inputs)
    net.load_state_dict(state, strict=True)
    record = RESULTS_DIR / "presentation2" / "results_presentation2.json"
    assert count_parameters(net) == json.loads(record.read_text())["n_weights"][f"{ds}|{model}"]


@pytest.mark.parametrize("ds", DATASETS)
def test_xgboost_checkpoint_matches_final_config(ds):
    model = checkpoints.load_xgboost(ds)
    assert model.n_features_in_ == 3 * N_INPUTS[ds]
    # Each level of a tree dump is indented by one more tab.
    depth = max(
        len(line) - len(line.lstrip("\t"))
        for tree in model.get_booster().get_dump()
        for line in tree.splitlines()
    )
    assert depth == checkpoints.final_params(ds, "XGBoost")["max_depth"]
