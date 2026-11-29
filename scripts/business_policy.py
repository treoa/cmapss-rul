"""Compare servicing on a fixed schedule with servicing when a model predicts few flights left.

A port of the shop-visit simulation behind the business impact slide of Presentation 2, run on
the held-out validation engines with the shipped seed-42 models. The engines are simulated and
the validation engines were also used for tuning, so the output compares policies on this data
and does not forecast savings for a real fleet.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cmapss_rul import checkpoints, data, paths  # noqa: E402
from cmapss_rul.tasks import MODELS  # noqa: E402

DATASETS = ("FD001", "FD004")
# An engine is serviced once its predicted RUL is at most the margin.
MARGINS = (20, 25, 30, 40)
HEADLINE_MARGIN = 30
SEED = 42


def fixed_schedules(life: pd.Series, fit_units: np.ndarray, val_units: np.ndarray) -> dict:
    """Service every engine at the shortest life seen, among all engines or the fit engines only."""
    shortest, shortest_fit = int(life.min()), int(life[fit_units].min())
    held_out = life[val_units]
    return {
        "n_val": len(val_units),
        "life_min": shortest,
        "life_mean": float(life.mean()),
        "life_max": int(life.max()),
        "S_fixed": shortest,
        "S_fit_only": shortest_fit,
        "val_life_mean": float(held_out.mean()),
        "val_life_min": int(held_out.min()),
        "fixed": {
            "life_used": float(np.mean(np.minimum(shortest, held_out) / held_out)),
            "flights_wasted": float(np.mean(held_out - shortest)),
            "failures": int((held_out < shortest).sum()),
        },
        "fixed_fit_only": {
            "life_used": float(np.mean(np.minimum(shortest_fit, held_out) / held_out)),
            # "<=" here and "<" above, as in the original simulation.
            "failures": int((held_out <= shortest_fit).sum()),
        },
    }


def service_on_prediction(
    predicted: np.ndarray, windows: data.Windows, life: pd.Series, margin: int
) -> dict:
    """Service each engine at the first cycle where its predicted RUL is at most ``margin``.

    An engine that is not serviced before its last cycle counts as a failure, with its whole
    life used and no flights wasted.
    """
    used, wasted, failures = [], [], 0
    for unit in np.unique(windows.unit):
        rows = windows.unit == unit
        flown = windows.end[rows] + 1
        due = np.flatnonzero(predicted[rows] <= margin)
        total = int(life[unit])
        if len(due) == 0 or flown[due[0]] >= total:
            failures += 1
            used.append(1.0)
            wasted.append(0)
        else:
            serviced = int(flown[due[0]])
            used.append(serviced / total)
            wasted.append(total - serviced)
    return {
        "life_used": float(np.mean(used)),
        "flights_wasted": float(np.mean(wasted)),
        "failures": failures,
        "min_left": int(min(wasted)),
    }


def simulate(dataset: str) -> dict:
    raw = data.load_raw(dataset, paths.data_dir())
    prepared = data.prepare(raw)
    life = prepared.train.groupby("unit").cycle.max()
    fit_units, val_units = data.holdout_split(life.index.to_numpy())
    held_out = prepared.train[prepared.train.unit.isin(val_units)]
    result = fixed_schedules(life, fit_units, np.sort(val_units))
    for model in MODELS:
        window = checkpoints.final_params(dataset, model)["window"]
        windows = data.make_windows(held_out, prepared.inputs, window)
        forecast = checkpoints.load_predictor(dataset, model, SEED, len(prepared.inputs))
        predicted = forecast(windows.x)
        result[model] = {
            margin: service_on_prediction(predicted, windows, life, margin) for margin in MARGINS
        }
    return result


def report(dataset: str, result: dict) -> None:
    print(f"{dataset}: {result['n_val']} held-out engines, fixed service at {result['S_fixed']}")
    policies = {"fixed schedule": result["fixed"]}
    policies.update({model: result[model][HEADLINE_MARGIN] for model in MODELS})
    for name, row in policies.items():
        print(
            f"  {name:15s} life used {100 * row['life_used']:5.1f}%  "
            f"flights wasted {row['flights_wasted']:6.2f}  failures {row['failures']}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    default = paths.RESULTS_DIR / "business" / "policy_results.json"
    parser.add_argument("--output", type=Path, default=default)
    args = parser.parse_args()

    torch.set_num_threads(1)
    results = {dataset: simulate(dataset) for dataset in DATASETS}
    print(f"model policies at a margin of {HEADLINE_MARGIN} predicted flights")
    for dataset, result in results.items():
        report(dataset, result)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=1) + "\n")
    print(f"all margins {MARGINS}: {args.output}")


if __name__ == "__main__":
    main()
