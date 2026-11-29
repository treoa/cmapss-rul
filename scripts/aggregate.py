"""Turn per-run JSON files into the tables under results/tables/."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cmapss_rul import data, paths, tasks  # noqa: E402
from cmapss_rul.metrics import paired_bootstrap, rmse  # noqa: E402

KEYS = ["window", "max_depth", "learning_rate", "hidden", "dropout", "width"]
NETWORKS = ("LSTM", "Transformer")
BANDS = ((0, 50, "RUL<50"), (50, 100, "50-99"), (100, 126, "100-125"))


def results_for(group: list[tasks.Task]) -> list[dict]:
    out = []
    for task in group:
        result = tasks.load_result(paths.runs_dir(), task)
        if result is None:
            raise FileNotFoundError(f"missing result: {task}")
        out.append(result)
    return out


def setting(result: dict) -> dict:
    return {k: result["params"][k] for k in KEYS if k in result["params"]}


def holdout_table() -> pd.DataFrame:
    """Validation errors of the single-split searches shown at Presentation 2."""
    path = paths.RESULTS_DIR / "presentation2" / "tuning_validation_errors_all_settings.csv"
    frame = pd.read_csv(path).rename(
        columns={"tree_depth": "max_depth", "lstm_units": "hidden", "transformer_width": "width"}
    )
    frame.loc[(frame.model == "Transformer"), "dropout"] = 0.1
    frame.loc[(frame.model == "LSTM") & frame.dropout.isna(), "dropout"] = 0.3
    return frame


def cross_validation() -> pd.DataFrame:
    rows = []
    for result in results_for(tasks.cv_tasks()):
        rows.append(
            {
                "dataset": result["dataset"],
                "model": result["model"],
                **setting(result),
                "fold": result["fold"],
                "rmse": result["score"]["RMSE"],
            }
        )
    long = pd.DataFrame(rows)
    keys = ["dataset", "model", *KEYS]
    long[KEYS] = long[KEYS].astype(float)
    table = (
        long.groupby(keys, dropna=False)
        .rmse.agg(cv_mean="mean", cv_std="std", folds="count")
        .reset_index()
    )
    folds = long.pivot_table(index=keys, columns="fold", values="rmse", dropna=False)
    folds = folds.dropna(how="all")
    folds.columns = [f"fold{c}" for c in folds.columns]
    table = table.merge(folds.reset_index(), on=keys, how="left")

    holdout = holdout_table()
    columns = [*keys, "val_rmse", "rank_in_search", "chosen"]
    on = {
        "XGBoost": ["window", "max_depth", "learning_rate"],
        "LSTM": ["window", "hidden", "dropout"],
        "Transformer": ["window", "width"],
    }
    merged = []
    for model, names in on.items():
        left = table[table.model == model]
        right = holdout[holdout.model == model][columns]
        merged.append(
            left.merge(
                right[["dataset", *names, "val_rmse", "rank_in_search", "chosen"]],
                on=["dataset", *names],
                how="left",
                validate="one_to_one",
            )
        )
    table = pd.concat(merged, ignore_index=True)
    if table.val_rmse.isna().any():
        raise ValueError("some cross-validated settings have no hold-out counterpart")
    table["cv_rank"] = table.groupby(["dataset", "model"]).cv_mean.rank(method="first").astype(int)
    table["chosen_holdout"] = table.chosen.eq("yes")
    table["chosen_cv"] = table.cv_rank.eq(1)
    return table.drop(columns="chosen").sort_values(["dataset", "model", "cv_rank"])


def sensitivity() -> pd.DataFrame:
    base_cfg = paths.load_config("base")
    study = paths.load_config("study")["sensitivity"]
    rows = []
    for ds in study["datasets"]:
        for model in tasks.MODELS:
            scores = {}
            for factor, value, params in tasks.sensitivity_variants(ds, model):
                group = [
                    tasks.Task(
                        ds,
                        model,
                        params,
                        base_cfg["min_end"]["presentation"][ds],
                        split="cv",
                        fold=fold,
                    )
                    for fold in range(base_cfg["cv"]["folds"])
                ]
                scores[(factor, value)] = np.array([r["score"]["RMSE"] for r in results_for(group)])
            reference = scores[("baseline", None)]
            chosen = tasks.sensitivity_variants(ds, model)[0][2]
            for (factor, value), values in scores.items():
                change = values - reference
                rows.append(
                    {
                        "dataset": ds,
                        "model": model,
                        "factor": factor,
                        "value": value,
                        "chosen_value": chosen.get(factor),
                        "cv_mean": values.mean(),
                        "cv_std": values.std(ddof=1),
                        "delta_mean": change.mean(),
                        "delta_std": change.std(ddof=1),
                        "folds_better": int((change < 0).sum()),
                    }
                )
    return pd.DataFrame(rows)


def extended_windows() -> pd.DataFrame:
    rows = [
        {
            "dataset": r["dataset"],
            "model": r["model"],
            "window": r["params"]["window"],
            "fold": r["fold"],
            "rmse": r["score"]["RMSE"],
        }
        for r in results_for(tasks.window_tasks())
    ]
    table = (
        pd.DataFrame(rows)
        .groupby(["dataset", "model", "window"])
        .rmse.agg(cv_mean="mean", cv_std="std")
        .reset_index()
    )
    padded = []
    for row in table.itertuples():
        raw = data.load_raw(row.dataset, paths.data_dir())
        lengths = raw.test.groupby("unit").cycle.max()
        padded.append(int((lengths < row.window).sum()))
    table["test_engines_padded"] = padded
    return table


def grid_table(kind: str) -> pd.DataFrame:
    rows = [
        {
            "dataset": r["dataset"],
            "model": r["model"],
            **setting(r),
            "val_rmse": r["score"]["RMSE"],
            "trees": r.get("n_trees"),
            "best_epoch": r.get("best_epoch"),
        }
        for r in results_for(tasks.grid_tasks(kind))
    ]
    table = pd.DataFrame(rows)
    table["rank"] = table.groupby(["dataset", "model"]).val_rmse.rank(method="first").astype(int)
    return table.sort_values(["dataset", "model", "rank"])


def test_summary(results: list[dict]) -> pd.DataFrame:
    rows = [
        {
            "dataset": r["dataset"],
            "model": r["model"],
            "seed": r["seed"],
            **setting(r),
            **{f"test_{k}": v for k, v in r["test_metrics"].items()},
            "val_rmse": r["score"]["RMSE"],
            "train_rmse": r["train"]["RMSE"],
            "n_fit_engines": r["n_fit_engines"],
        }
        for r in results
    ]
    long = pd.DataFrame(rows)
    agg = (
        long.groupby(["dataset", "model"])
        .agg(
            window=("window", "first"),
            n_fit_engines=("n_fit_engines", "first"),
            seeds=("seed", "count"),
            rmse_mean=("test_RMSE", "mean"),
            rmse_std=("test_RMSE", lambda v: v.std(ddof=0)),
            mae_mean=("test_MAE", "mean"),
            nasa_mean=("test_NASA", "mean"),
            val_rmse=("val_rmse", "mean"),
            train_rmse=("train_rmse", "mean"),
        )
        .reset_index()
    )
    xgb = agg[agg.model == "XGBoost"].set_index("dataset").rmse_mean
    agg["gain_vs_xgboost_pct"] = 100 * (1 - agg.rmse_mean / agg.dataset.map(xgb))
    return agg


def predictions(results: list[dict]) -> dict[tuple[str, str], np.ndarray]:
    ordered = sorted(results, key=lambda r: r["seed"])
    out: dict[tuple[str, str], list] = {}
    for r in ordered:
        out.setdefault((r["dataset"], r["model"]), []).append(r["test_prediction"])
    return {k: np.array(v) for k, v in out.items()}


def labels(dataset: str, capped: bool = True) -> np.ndarray:
    rul = data.load_raw(dataset, paths.data_dir()).test_rul
    return np.minimum(rul, data.RUL_CAP) if capped else rul


def history_lengths(dataset: str) -> np.ndarray:
    """Recorded cycles of every test engine, in engine order."""
    raw = data.load_raw(dataset, paths.data_dir())
    return raw.test.groupby("unit").cycle.max().to_numpy()


def window_lengths(results: list[dict]) -> dict[tuple[str, str], int]:
    return {(r["dataset"], r["model"]): r["params"]["window"] for r in results}


def short_history_split(finals: dict[str, list[dict]]) -> pd.DataFrame:
    """Test error on engines shorter than the model's window (padded) and on the others."""
    rows = []
    for study, results in finals.items():
        windows = window_lengths(results)
        for (ds, model), guess in predictions(results).items():
            y = labels(ds)
            short = history_lengths(ds) < windows[(ds, model)]
            row = {
                "study": study,
                "dataset": ds,
                "model": model,
                "window": windows[(ds, model)],
                "engines": len(y),
                "engines_short": int(short.sum()),
            }
            for name, keep in (("short", short), ("full_window", ~short)):
                if keep.any():
                    row[f"rmse_{name}"] = np.mean([rmse(y[keep], p[keep]) for p in guess])
                    row[f"bias_{name}"] = np.mean(guess[:, keep] - y[keep])
            rows.append(row)
    return pd.DataFrame(rows)


def bootstrap_rows(
    study: str, models: list[dict], baseline: list[dict], base_name: str
) -> list[dict]:
    """Each model against ``base_name``, on all test engines and on those neither model pads."""
    guesses, base = predictions(models), predictions(baseline)
    windows, base_windows = window_lengths(models), window_lengths(baseline)
    rows = []
    for (ds, model), guess in guesses.items():
        if (ds, base_name) not in base or model == base_name:
            continue
        y = labels(ds)
        longest = max(windows[(ds, model)], base_windows[(ds, base_name)])
        for engines, keep in (
            ("all", np.ones(len(y), dtype=bool)),
            ("full_window", history_lengths(ds) >= longest),
        ):
            stats = paired_bootstrap(y[keep], base[(ds, base_name)][:, keep], guess[:, keep])
            rows.append(
                {
                    "study": study,
                    "dataset": ds,
                    "model": model,
                    "baseline": base_name,
                    "engines": engines,
                    "n_engines": int(keep.sum()),
                    **stats,
                }
            )
    return rows


def bands_and_cap(preds: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    bands, cap = [], []
    for (ds, model), guess in preds.items():
        y = labels(ds)
        for low, high, name in BANDS:
            keep = (y >= low) & (y < high)
            bands.append(
                {
                    "dataset": ds,
                    "model": model,
                    "band": name,
                    "engines": int(keep.sum()),
                    "rmse": np.mean([rmse(y[keep], p[keep]) for p in guess]),
                }
            )
        full = labels(ds, capped=False)
        cap.append(
            {
                "dataset": ds,
                "model": model,
                "rmse_capped_labels": np.mean([rmse(y, p) for p in guess]),
                "rmse_uncapped_labels": np.mean([rmse(full, p) for p in guess]),
                "engines_above_cap": int((full > data.RUL_CAP).sum()),
            }
        )
    return pd.DataFrame(bands), pd.DataFrame(cap)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=paths.RESULTS_DIR / "tables")
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)

    def save(frame: pd.DataFrame, name: str) -> None:
        frame.to_csv(out / f"{name}.csv", index=False, float_format="%.4f")
        print(f"{name}: {len(frame)} rows")

    save(cross_validation(), "cv_search")
    save(sensitivity(), "sensitivity")
    save(extended_windows(), "extended_windows")
    for kind in ("uniform", "global_scaling", "rich_features"):
        save(grid_table(kind), f"{kind}_grid")

    second = tasks.second_stage(paths.runs_dir())
    finals = {name: results_for(group) for name, group in second.items()}
    finals["reproduce"] = results_for(tasks.reproduce_tasks())
    for name, results in finals.items():
        save(test_summary(results), name if name != "reproduce" else "reproduce_final")

    rows = []
    for name in ("reproduce", "uniform_final", "global_scaling_final", "matched_size_final"):
        rows += bootstrap_rows(name, finals[name], finals[name], "XGBoost")
    rows += bootstrap_rows(
        "rich_vs_networks", finals["uniform_final"], finals["rich_features_final"], "XGBoost"
    )
    save(pd.DataFrame(rows), "bootstrap")
    transformer, lstm = (
        [r for r in finals["reproduce"] if r["model"] == model] for model in ("Transformer", "LSTM")
    )
    save(
        pd.DataFrame(bootstrap_rows("transformer_vs_lstm", transformer, lstm, "LSTM")),
        "bootstrap_transformer_vs_lstm",
    )
    save(short_history_split(finals), "short_history_split")

    bands, cap = bands_and_cap(predictions(finals["reproduce"]))
    save(bands, "error_by_rul_band")
    save(cap, "label_cap_effect")

    every = [r for group in tasks.first_stage().values() for r in results_for(group)]
    every += [r for group in finals.values() for r in group]
    unique = {r["task_id"]: r for r in every}
    summary = {
        "model_fits": len(unique),
        "network_fits": sum(r["model"] in NETWORKS for r in unique.values()),
        "core_hours": round(sum(r["seconds"] for r in unique.values()) / 3600, 1),
        "versions": sorted(
            {
                f"torch {r['versions']['torch']}, xgboost {r['versions']['xgboost']}, "
                f"python {r['versions']['python']}"
                for r in unique.values()
            }
        ),
    }
    (out / "run_summary.json").write_text(json.dumps(summary, indent=1))
    print(summary)


if __name__ == "__main__":
    main()
