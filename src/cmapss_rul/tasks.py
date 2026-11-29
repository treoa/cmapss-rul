"""One task is one model fit: data split, preprocessing, training and scoring."""

import hashlib
import itertools
import json
import os
import platform
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
import xgboost as xgb

from . import data
from .features import FEATURE_SETS
from .metrics import evaluate
from .models import build_network, count_parameters
from .paths import load_config
from .train import fit_xgboost, predict, train_network

MODELS = ("XGBoost", "LSTM", "Transformer")


@dataclass(frozen=True)
class Task:
    dataset: str
    model: str
    params: dict = field(hash=False)
    min_end: int
    seed: int = 42
    split: str = "holdout"  # "holdout" or "cv"
    fold: int = -1
    scaling: str = "regime"
    features: str = "basic"
    n_fit: int = 0  # 0 keeps every fit engine
    draw: int = 0
    test: bool = False

    @property
    def task_id(self) -> str:
        text = json.dumps(asdict(self), sort_keys=True)
        return hashlib.sha1(text.encode()).hexdigest()[:16]


def full_params(model: str, chosen: dict) -> dict:
    """Spell out every hyperparameter so that identical settings share one task id."""
    base = load_config("base")["defaults"][model]
    return {**base, **chosen}


def expand(model: str, grid: dict) -> list[dict]:
    keys = list(grid)
    return [
        full_params(model, dict(zip(keys, values, strict=True)))
        for values in itertools.product(*(grid[k] for k in keys))
    ]


def reproduce_tasks() -> list[Task]:
    """The Presentation 2 final models, retrained and scored on test."""
    base, final = load_config("base"), load_config("final")
    return [
        Task(
            ds,
            model,
            full_params(model, final[ds][model]),
            base["min_end"]["presentation"][ds],
            seed=seed,
            test=True,
        )
        for ds in final
        for model in MODELS
        for seed in base["seeds"]
    ]


def cv_tasks() -> list[Task]:
    """Engine-grouped cross-validation of every setting in the presentation grids."""
    base, grid = load_config("base"), load_config("grid")["presentation"]
    return [
        Task(ds, model, params, base["min_end"]["presentation"][ds], split="cv", fold=fold)
        for ds in grid
        for model in MODELS
        for params in expand(model, grid[ds][model])
        for fold in range(base["cv"]["folds"])
    ]


def sensitivity_variants(ds: str, model: str) -> list[tuple[str, object, dict]]:
    """(factor, value, params) for the baseline and each one-factor change."""
    chosen = full_params(model, load_config("final")[ds][model])
    out = [("baseline", None, chosen)]
    for factor, values in load_config("study")["sensitivity"][model].items():
        for value in values:
            if value != chosen[factor]:
                out.append((factor, value, {**chosen, factor: value}))
    return out


def sensitivity_tasks() -> list[Task]:
    base, study = load_config("base"), load_config("study")["sensitivity"]
    return [
        Task(ds, model, params, base["min_end"]["presentation"][ds], split="cv", fold=fold)
        for ds in study["datasets"]
        for model in MODELS
        for _, _, params in sensitivity_variants(ds, model)
        for fold in range(base["cv"]["folds"])
    ]


def window_tasks() -> list[Task]:
    base, study = load_config("base"), load_config("study")["extended_windows"]
    final = load_config("final")
    return [
        Task(
            ds,
            model,
            full_params(model, {**final[ds][model], "window": window}),
            base["min_end"]["extended_windows"],
            split="cv",
            fold=fold,
        )
        for ds in study["datasets"]
        for model in MODELS
        for window in study["windows"]
        for fold in range(base["cv"]["folds"])
    ]


def grid_tasks(kind: str) -> list[Task]:
    """Hold-out searches under the uniform grid: "uniform", "global_scaling" or "rich_features"."""
    min_end = load_config("base")["min_end"]["uniform"]
    grid = load_config("grid")["uniform"]
    datasets = load_config("study")[kind]["datasets"]
    models = ("XGBoost",) if kind == "rich_features" else MODELS
    options = {
        "uniform": {},
        "global_scaling": {"scaling": "global"},
        "rich_features": {"features": "rich"},
    }[kind]
    cap = load_config("study")[kind].get("xgboost_max_trees")
    return [
        Task(
            ds,
            model,
            {**params, "max_trees": cap} if cap and model == "XGBoost" else params,
            min_end,
            **options,
        )
        for ds in datasets
        for model in models
        for params in expand(model, grid[model])
    ]


def first_stage() -> dict[str, list[Task]]:
    return {
        "reproduce": reproduce_tasks(),
        "cv": cv_tasks(),
        "sensitivity": sensitivity_tasks(),
        "windows": window_tasks(),
        "uniform_grid": grid_tasks("uniform"),
        "global_scaling_grid": grid_tasks("global_scaling"),
        "rich_features_grid": grid_tasks("rich_features"),
    }


def load_result(runs: Path, task: Task) -> dict | None:
    path = runs / f"{task.task_id}.json"
    return json.loads(path.read_text()) if path.exists() else None


def best_on_validation(runs: Path, tasks: list[Task]) -> dict[tuple[str, str], Task]:
    """Per (dataset, model) the task with the lowest validation RMSE; fails if any is missing."""
    best: dict[tuple[str, str], tuple[float, Task]] = {}
    for task in tasks:
        result = load_result(runs, task)
        if result is None:
            raise FileNotFoundError(f"missing result for {task}")
        key, score = (task.dataset, task.model), result["score"]["RMSE"]
        if key not in best or score < best[key][0]:
            best[key] = (score, task)
    return {key: task for key, (_, task) in best.items()}


def final_from(chosen: Task, seed: int, n_fit: int = 0, draw: int = 0) -> Task:
    return Task(**{**asdict(chosen), "seed": seed, "n_fit": n_fit, "draw": draw, "test": True})


def second_stage(runs: Path) -> dict[str, list[Task]]:
    """Test-set runs of the settings that won each hold-out search."""
    seeds = load_config("base")["seeds"]
    study = load_config("study")
    out = {}
    for kind in ("uniform", "global_scaling", "rich_features"):
        chosen = best_on_validation(runs, grid_tasks(kind))
        out[f"{kind}_final"] = [final_from(t, s) for t in chosen.values() for s in seeds]
    matched = study["matched_size"]
    chosen = best_on_validation(runs, grid_tasks("uniform"))
    out["matched_size_final"] = [
        final_from(task, draw, n_fit=matched["n_fit"], draw=draw)
        for (ds, _), task in chosen.items()
        if ds in matched["datasets"]
        for draw in matched["draws"]
    ]
    return out


def split_engines(task: Task, units: np.ndarray) -> dict[str, np.ndarray | None]:
    """Engine ids for fitting, early stopping, scoring and preprocessing statistics."""
    base = load_config("base")
    if task.split == "holdout":
        fit, val = data.holdout_split(units)
        prep = None  # original protocol: statistics from every training engine
        if task.n_fit:
            chooser = np.random.RandomState(task.draw)
            fit = chooser.choice(fit, task.n_fit, replace=False)
            prep = np.concatenate([fit, val])
        return {"fit": fit, "stop": val, "score": val, "prep": prep}
    cv = base["cv"]
    folds = data.engine_folds(units, cv["folds"], cv["fold_seed"])
    score = folds[task.fold]
    rest = np.setdiff1d(units, score)
    fit, stop = data.holdout_split(rest, cv["stop_fraction"], seed=1000 + task.fold)
    return {"fit": fit, "stop": stop, "score": score, "prep": rest}


def run_task(task: Task, data_dir: Path, checkpoint_dir: Path | None = None) -> dict:
    started = time.time()
    torch.set_num_threads(1)
    raw = data.load_raw(task.dataset, data_dir)
    engines = split_engines(task, np.array(sorted(raw.train.unit.unique())))
    prepared = data.prepare(raw, engines["prep"], task.scaling)
    length = task.params["window"]
    windows = data.make_windows(prepared.train, prepared.inputs, length)
    late = windows.end >= task.min_end
    rows = {
        "fit": np.isin(windows.unit, engines["fit"]),
        "stop": np.isin(windows.unit, engines["stop"]) & late,
        "score": np.isin(windows.unit, engines["score"]) & late,
    }
    rows["train"] = rows["fit"] & late
    test = data.make_windows(prepared.test, prepared.inputs, length, last_only=True)

    result = {**asdict(task), "task_id": task.task_id, "n_inputs": len(prepared.inputs)}
    result.update({f"n_{name}_windows": int(mask.sum()) for name, mask in rows.items()})
    result["n_fit_engines"] = int(len(engines["fit"]))

    if task.model == "XGBoost":
        features = FEATURE_SETS[task.features]
        x_all = features(windows.x)
        model = fit_xgboost(
            x_all[rows["fit"]],
            windows.y[rows["fit"]],
            x_all[rows["stop"]],
            windows.y[rows["stop"]],
            task.params,
            task.seed,
            max_trees=task.params.get("max_trees", 3000),
        )

        def forecast(x: np.ndarray) -> np.ndarray:
            return np.clip(model.predict(x), 0, data.RUL_CAP)

        parts = {name: x_all[rows[name]] for name in ("train", "stop", "score")}
        parts["test"] = features(test.x)
        result["n_trees"] = int(model.best_iteration) + 1
    else:
        model, best_epoch, history = train_network(
            lambda: build_network(task.model, task.params, len(prepared.inputs)),
            windows.x[rows["fit"]],
            windows.y[rows["fit"]],
            windows.x[rows["stop"]],
            windows.y[rows["stop"]],
            task.seed,
            lr=task.params["lr"],
            batch_size=task.params["batch_size"],
            weight_decay=task.params["weight_decay"],
        )

        def forecast(x: np.ndarray) -> np.ndarray:
            return predict(model, x)

        parts = {name: windows.x[rows[name]] for name in ("train", "stop", "score")}
        parts["test"] = test.x
        result.update(
            best_epoch=best_epoch,
            history=[round(h, 4) for h in history],
            n_parameters=count_parameters(model),
        )

    for name in ("train", "stop", "score"):
        result[name] = evaluate(windows.y[rows[name]], forecast(parts[name]))
    if task.test:
        guesses = forecast(parts["test"])
        result["test_metrics"] = evaluate(prepared.y_test, guesses)
        result["test_prediction"] = [round(float(v), 4) for v in guesses]
        if checkpoint_dir is not None:
            save_model(model, task, checkpoint_dir)
    result["seconds"] = round(time.time() - started, 1)
    result["versions"] = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "xgboost": xgb.__version__,
        "host": platform.node(),
    }
    return result


def save_model(model, task: Task, folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    if task.model == "XGBoost":
        model.save_model(folder / f"{task.task_id}.json")
    else:
        torch.save(model.state_dict(), folder / f"{task.task_id}.pt")


def write_result(runs: Path, result: dict) -> None:
    """Write atomically so that a killed job never leaves half a file."""
    runs.mkdir(parents=True, exist_ok=True)
    final = runs / f"{result['task_id']}.json"
    partial = final.with_suffix(f".tmp{os.getpid()}")
    partial.write_text(json.dumps(result))
    partial.replace(final)
