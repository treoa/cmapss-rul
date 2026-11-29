"""Do short engine histories explain part of XGBoost's test error?

Compares four ways of handling padded windows, chooses one on truncated validation engines and
scores only that one and the unchanged model on test. The rules are in
results/protocol_addendum.md. Needs the runs and checkpoints of the "reproduce" experiment.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cmapss_rul import data, paths, tasks  # noqa: E402
from cmapss_rul.features import basic_features, recorded_features  # noqa: E402
from cmapss_rul.metrics import paired_bootstrap, rmse  # noqa: E402
from cmapss_rul.models import build_network  # noqa: E402
from cmapss_rul.train import fit_xgboost, predict  # noqa: E402

SHORTEST = 20
# name: (also train on padded windows, compute features over the recorded cycles only)
VARIANTS = {
    "unchanged": (False, False),
    "recorded_only": (False, True),
    "augmented": (True, False),
    "augmented_recorded_only": (True, True),
}


def select(windows: data.Windows, keep: np.ndarray) -> data.Windows:
    return data.Windows(windows.x[keep], windows.y[keep], windows.unit[keep], windows.end[keep])


def window_sets(dataset: str, length: int, min_end: int) -> tuple[dict, data.Prepared]:
    """Fit, validation, truncated and test windows of the single hold-out split."""
    raw = data.load_raw(dataset, paths.data_dir())
    prepared = data.prepare(raw)
    fit, val = data.holdout_split(np.array(sorted(raw.train.unit.unique())))
    every = data.make_windows(prepared.train, prepared.inputs, length)

    def cut(units: np.ndarray) -> data.Windows:
        frame = prepared.train[prepared.train.unit.isin(units)]
        return data.truncated_windows(frame, prepared.inputs, length, SHORTEST)

    sets = {
        "fit": select(every, np.isin(every.unit, fit)),
        "val": select(every, np.isin(every.unit, val) & (every.end >= min_end)),
        "fit_cut": cut(fit),
        "val_cut": cut(val),
        "test": data.make_windows(prepared.test, prepared.inputs, length, last_only=True),
    }
    return sets, prepared


def tree_features(windows: data.Windows, trim: bool) -> np.ndarray:
    if not trim:
        return basic_features(windows.x)
    recorded = np.minimum(windows.end + 1, windows.x.shape[1])
    return recorded_features(windows.x, recorded)


def run_xgboost(task: tasks.Task, sets: dict, variant: str) -> dict:
    augment, trim = VARIANTS[variant]
    parts = [sets["fit"], sets["fit_cut"]] if augment else [sets["fit"]]
    model = fit_xgboost(
        np.concatenate([tree_features(p, trim) for p in parts]),
        np.concatenate([p.y for p in parts]),
        tree_features(sets["val"], trim),
        sets["val"].y,
        task.params,
        task.seed,
    )

    def forecast(name: str) -> np.ndarray:
        return np.clip(model.predict(tree_features(sets[name], trim)), 0, data.RUL_CAP)

    return {name: forecast(name) for name in ("val", "val_cut", "test")}


def run_network(task: tasks.Task, sets: dict, n_inputs: int) -> dict:
    net = build_network(task.model, task.params, n_inputs)
    path = paths.checkpoint_dir() / f"{task.task_id}.pt"
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return {name: predict(net, sets[name].x) for name in ("val", "val_cut", "test")}


def compare_with_run(task: tasks.Task, guesses: np.ndarray) -> None:
    """Report how far a rebuilt model is from the stored predictions of the same task."""
    stored = tasks.load_result(paths.runs_dir(), task)
    if stored is None:
        raise FileNotFoundError(f"missing reproduce run: {task}")
    gap = np.abs(guesses - np.array(stored["test_prediction"])).max()
    print(f"{task.dataset} {task.model} seed {task.seed}: largest gap to stored run {gap:.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=paths.RESULTS_DIR / "tables")
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)

    validation, test, boot = [], [], []
    for dataset in paths.load_config("final"):
        guesses: dict[tuple[str, str], list[dict]] = {}
        scored = {}
        for task in (t for t in tasks.reproduce_tasks() if t.dataset == dataset):
            sets, prepared = window_sets(dataset, task.params["window"], task.min_end)
            scored[task.model] = sets
            if task.model == "XGBoost":
                for variant in VARIANTS:
                    result = run_xgboost(task, sets, variant)
                    guesses.setdefault((task.model, variant), []).append(result)
                    if variant == "unchanged":
                        compare_with_run(task, result["test"])
            else:
                result = run_network(task, sets, len(prepared.inputs))
                guesses.setdefault((task.model, "unchanged"), []).append(result)
                compare_with_run(task, result["test"])

        rows = []
        for (model, variant), runs in guesses.items():
            sets = scored[model]
            rows.append(
                {
                    "dataset": dataset,
                    "model": model,
                    "variant": variant,
                    "val_rmse": np.mean([rmse(sets["val"].y, r["val"]) for r in runs]),
                    "truncated_rmse": np.mean(
                        [rmse(sets["val_cut"].y, r["val_cut"]) for r in runs]
                    ),
                    "truncated_windows": len(sets["val_cut"].y),
                }
            )
        trees = [r for r in rows if r["model"] == "XGBoost"]
        chosen = min(trees, key=lambda r: r["truncated_rmse"])["variant"]
        for row in rows:
            row["chosen"] = row["model"] == "XGBoost" and row["variant"] == chosen
        validation += rows

        lengths = (
            data.load_raw(dataset, paths.data_dir()).test.groupby("unit").cycle.max().to_numpy()
        )
        truth = prepared.y_test
        tested = {
            key: np.array([r["test"] for r in runs])
            for key, runs in guesses.items()
            if key[1] in ("unchanged", chosen)
        }
        for (model, variant), predictions in tested.items():
            short = lengths < scored[model]["test"].x.shape[1]
            test.append(
                {
                    "dataset": dataset,
                    "model": model,
                    "variant": variant,
                    "engines_short": int(short.sum()),
                    **{
                        f"rmse_{name}": np.mean([rmse(truth[keep], p[keep]) for p in predictions])
                        for name, keep in (
                            ("all", np.ones_like(short)),
                            ("short", short),
                            ("full_window", ~short),
                        )
                    },
                }
            )
        for (model, _), predictions in tested.items():
            if model == "XGBoost":
                continue
            stats = paired_bootstrap(truth, tested[("XGBoost", chosen)], predictions)
            boot.append({"dataset": dataset, "model": model, "baseline_variant": chosen, **stats})

    for name, rows in (
        ("padding_validation", validation),
        ("padding_test", test),
        ("padding_bootstrap", boot),
    ):
        frame = pd.DataFrame(rows)
        frame.to_csv(out / f"{name}.csv", index=False, float_format="%.4f")
        print(f"\n{name}\n{frame.to_string(index=False, float_format='%.3f')}")


if __name__ == "__main__":
    main()
