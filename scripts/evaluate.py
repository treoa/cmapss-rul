"""Recompute the test metrics of the shipped checkpoints and check them against Presentation 2.

Networks are compared through the mean test RMSE of seeds 42 to 44 stored in
results_presentation2.json. Only the seed-42 XGBoost models are shipped, so each of them is
compared with the seed-42 value printed by the Presentation 2 notebook. The exit status is 1
if any comparison differs by more than 0.01 RMSE.
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cmapss_rul import checkpoints, data, paths  # noqa: E402
from cmapss_rul.metrics import evaluate  # noqa: E402
from cmapss_rul.tasks import MODELS  # noqa: E402

DATASETS = ("FD001", "FD004")
REFERENCE = paths.RESULTS_DIR / "presentation2" / "results_presentation2.json"
# Rounded to two decimals in the stored notebook output.
XGBOOST_SEED42_RMSE = {"FD001": 12.30, "FD004": 14.97}
TOLERANCE = 0.01


def score_checkpoints(dataset: str) -> list[dict]:
    """Test metrics of every shipped checkpoint of one dataset, one row per seed."""
    prepared = data.prepare(data.load_raw(dataset, paths.data_dir()))
    rows = []
    for model in MODELS:
        window = checkpoints.final_params(dataset, model)["window"]
        x = data.make_windows(prepared.test, prepared.inputs, window, last_only=True).x
        for seed in checkpoints.SEEDS[model]:
            forecast = checkpoints.load_predictor(dataset, model, seed, len(prepared.inputs))
            metrics = evaluate(prepared.y_test, forecast(x))
            rows.append({"dataset": dataset, "model": model, "seed": seed, **metrics})
    return rows


def with_references(per_seed: pd.DataFrame) -> pd.DataFrame:
    """Add a mean row per network and attach the recorded RMSE to every row that has one."""
    summary = json.loads(REFERENCE.read_text())["summary"]
    parts = []
    for (dataset, model), group in per_seed.groupby(["dataset", "model"], sort=False):
        if model == "XGBoost":
            group = group.assign(
                reference_RMSE=XGBOOST_SEED42_RMSE[dataset], reference="notebook output, seed 42"
            )
        else:
            mean = group[["RMSE", "MAE", "NASA"]].mean().to_dict()
            row = {
                "dataset": dataset,
                "model": model,
                "seed": "mean",
                **mean,
                "reference_RMSE": summary[f"{dataset}|{model}"]["test"]["RMSE"][0],
                "reference": "results_presentation2.json, mean of 3 seeds",
            }
            group = pd.concat([group, pd.DataFrame([row])])
        parts.append(group)
    table = pd.concat(parts, ignore_index=True)
    # Adding 0.0 turns the -0.0 left by rounding into 0.0.
    table["difference"] = (table.RMSE - table.reference_RMSE).round(6) + 0.0
    return table[
        ["dataset", "model", "seed", "RMSE", "MAE", "NASA"]
        + ["reference_RMSE", "difference", "reference"]
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    default = paths.RESULTS_DIR / "tables" / "checkpoint_test_metrics.csv"
    parser.add_argument("--output", type=Path, default=default)
    args = parser.parse_args()

    torch.set_num_threads(1)
    rows = [row for dataset in DATASETS for row in score_checkpoints(dataset)]
    table = with_references(pd.DataFrame(rows))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output, index=False, float_format="%.4f")
    print(table.drop(columns="reference").to_string(index=False, na_rep="", float_format="%.4f"))

    compared = table.dropna(subset="reference_RMSE")
    mismatches = compared[~(compared.difference.abs() <= TOLERANCE)]
    if len(mismatches):
        print(f"\nMISMATCH above {TOLERANCE} RMSE:\n{mismatches.to_string(index=False)}")
        return 1
    print(f"\nall {len(compared)} comparisons within {TOLERANCE} RMSE; table: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
