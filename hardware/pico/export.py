import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import xgboost as xgb

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "src")]

import edge_lib  # noqa: E402

from cmapss_rul import checkpoints, paths  # noqa: E402
from cmapss_rul.tasks import MODELS  # noqa: E402

SKETCH_SRC = HERE / "pico_rul_bench" / "src"
# Column order of the lines printed by host_check.c, after the engine number.
C_COLUMNS = ("XGBoost", "LSTM", "Transformer")


def export(dataset: str, all_engines_dir: str | None) -> dict[str, np.ndarray]:
    # One thread: a second OpenMP runtime in the process can make XGBoost segfault (seen on macOS).
    with xgb.config_context(nthread=1):
        info, predictions, _ = edge_lib.export_all(
            dataset,
            paths.data_dir(),
            checkpoints.SHIPPED_DIR / "networks",
            checkpoints.SHIPPED_DIR / "xgboost",
            SKETCH_SRC,
            all_engines_dir=all_engines_dir,
        )
    for model in MODELS:
        rmse = round(info[model]["python_test_RMSE"], 4)
        print(dataset, model, info[model]["model_bytes"], "bytes, test RMSE", rmse)
    return predictions


def check_on_pc(dataset: str, predictions: dict[str, np.ndarray], all_engines_dir: str) -> None:
    output = edge_lib.pc_check(dataset, SKETCH_SRC, all_engines_dir, here=HERE)
    if output is None:
        raise SystemExit("gcc was not found, so the C code could not be checked")
    for column, model in enumerate(C_COLUMNS, 1):
        difference = np.abs(output[:, column] - predictions[model])
        largest = round(float(difference.max()), 5)
        print(dataset, model, "largest difference between C and Python", largest, "cycles")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="compare the C code with Python")
    args = parser.parse_args()

    torch.set_num_threads(1)
    for dataset in ("FD001", "FD004"):
        with tempfile.TemporaryDirectory() as everything:
            predictions = export(dataset, everything if args.check else None)
            if args.check:
                check_on_pc(dataset, predictions, everything)


if __name__ == "__main__":
    main()
