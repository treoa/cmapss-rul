import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cmapss_rul import paths, tasks  # noqa: E402

SAMPLE_DIR = paths.REPO_ROOT / "data" / "sample"
SETTINGS = {
    "XGBoost": {"window": 30, "max_depth": 3, "learning_rate": 0.1},
    "LSTM": {"window": 30, "hidden": 16},
    "Transformer": {"window": 30, "width": 16},
}


def main() -> None:
    for model, chosen in SETTINGS.items():
        params = tasks.full_params(model, chosen)
        task = tasks.Task("FD004", model, params, min_end=chosen["window"] - 1, test=True)
        result = tasks.run_task(task, SAMPLE_DIR)
        print(model, result["n_inputs"], "inputs,", result["n_fit_windows"], "fit windows")
        print("validation RMSE", round(result["score"]["RMSE"], 2))
        print("test RMSE", round(result["test_metrics"]["RMSE"], 2))
    print("smoke run passed")


if __name__ == "__main__":
    main()
