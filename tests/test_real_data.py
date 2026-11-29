"""Checks that need the downloaded C-MAPSS files; each is skipped when its files are absent."""

import json

import numpy as np
import pytest

from cmapss_rul import checkpoints, data, paths
from cmapss_rul.metrics import rmse

# (training engines, test engines, inputs kept)
SHAPES = {"FD001": (100, 100, 14), "FD004": (249, 248, 15)}


def require(*names: str) -> None:
    if not all((paths.data_dir() / name).exists() for name in names):
        pytest.skip("C-MAPSS files not downloaded")


@pytest.mark.parametrize("ds", sorted(data.ENGINES))
def test_engine_counts(ds):
    require(f"train_{ds}.txt", f"test_{ds}.txt", f"RUL_{ds}.txt")
    raw = data.load_raw(ds, paths.data_dir())
    assert (raw.train.unit.nunique(), raw.test.unit.nunique()) == data.ENGINES[ds]
    assert len(raw.test_rul) == raw.test.unit.nunique()


@pytest.mark.parametrize("ds", sorted(SHAPES))
def test_prepared_shapes_and_shipped_models(ds):
    require(f"train_{ds}.txt", f"test_{ds}.txt", f"RUL_{ds}.txt")
    prepared = data.prepare(data.load_raw(ds, paths.data_dir()))
    n_train, n_test, n_inputs = SHAPES[ds]
    assert prepared.train.unit.nunique() == n_train
    assert len(prepared.y_test) == n_test
    assert len(prepared.inputs) == n_inputs
    assert np.isfinite(prepared.test[prepared.inputs].to_numpy()).all()

    # Seed-42 test errors recorded when the models were exported for the Pico.
    recorded = json.loads((paths.REPO_ROOT / "hardware" / "pico" / "export_info.json").read_text())
    for model in checkpoints.SEEDS:
        window = checkpoints.final_params(ds, model)["window"]
        x = data.make_windows(prepared.test, prepared.inputs, window, last_only=True).x
        forecast = checkpoints.load_predictor(ds, model, 42, n_inputs)
        expected = recorded[ds][model]["python_test_RMSE"]
        assert rmse(prepared.y_test, forecast(x)) == pytest.approx(expected, abs=1e-3)
