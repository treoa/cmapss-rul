"""Draw the report figures and write its LaTeX table bodies from the result files."""

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cmapss_rul import data, paths  # noqa: E402
from cmapss_rul.features import basic_features  # noqa: E402
from cmapss_rul.metrics import rmse  # noqa: E402

COLUMN, TEXT = 3.45, 7.1  # IEEE two-column widths in inches
INK, SECOND, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
MODELS = ("XGBoost", "LSTM", "Transformer")
COLOR = {"XGBoost": "#257de0", "LSTM": "#f47230", "Transformer": "#00b894"}
MARKER = {"XGBoost": "o", "LSTM": "s", "Transformer": "^"}
LINE = {"XGBoost": "-", "LSTM": "--", "Transformer": "-."}
REGIME_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
REGIME_MARKERS = ["o", "s", "^", "D", "v", "P"]
BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#f2f8ff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced"]
)

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 7,
        "axes.titlesize": 7.5,
        "axes.labelsize": 7,
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5,
        "legend.fontsize": 6.5,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 0.6,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": SECOND,
        "ytick.color": SECOND,
        "grid.color": GRID,
        "grid.linewidth": 0.5,
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)

TABLES = paths.RESULTS_DIR / "tables"
P2 = paths.RESULTS_DIR / "presentation2"


def table(name: str) -> pd.DataFrame:
    return pd.read_csv(TABLES / f"{name}.csv")


def presentation() -> dict:
    return json.loads((P2 / "results_presentation2.json").read_text())


class Writer:
    """Save each figure as PDF for LaTeX and PNG for the repository."""

    def __init__(self, report: Path):
        self.figures = report / "figures"
        self.tables = report / "tables"
        self.png = paths.RESULTS_DIR / "figures"
        for folder in (self.figures, self.tables, self.png):
            folder.mkdir(parents=True, exist_ok=True)

    def figure(self, fig: plt.Figure, name: str) -> None:
        fig.savefig(self.figures / f"{name}.pdf", metadata={"CreationDate": None})
        fig.savefig(self.png / f"{name}.png", dpi=200)
        plt.close(fig)
        print("figure", name)

    def latex(self, name: str, rows: list[str]) -> None:
        (self.tables / f"{name}.tex").write_text("\n".join(rows) + "\n")
        print("table", name)


def regimes_figure(out: Writer) -> None:
    raw = data.load_raw("FD004", paths.data_dir())
    prepared = data.prepare(raw)
    one_raw = raw.train[raw.train.unit == 1]
    one = prepared.train[prepared.train.unit == 1]
    # Colours and markers follow the conditions in order of altitude.
    altitude = raw.train.os1.groupby(prepared.train.regime).mean().sort_values()

    fig, axes = plt.subplots(1, 2, figsize=(COLUMN, 1.2), layout="constrained")
    for i, regime in enumerate(altitude.index):
        keep = (one.regime == regime).to_numpy()
        for ax, sensor in zip(axes, (one_raw.s11, one.s11), strict=True):
            ax.scatter(
                one.cycle.to_numpy()[keep],
                sensor.to_numpy()[keep],
                color=REGIME_COLORS[i],
                marker=REGIME_MARKERS[i],
                s=4,
                linewidths=0,
            )
    axes[0].set(xlabel="cycle", ylabel="sensor 11, raw")
    axes[0].set_title("(a) before scaling", loc="left")
    axes[1].set(xlabel="cycle", ylabel="sensor 11, scaled")
    axes[1].set_title("(b) after scaling", loc="left")
    for ax in axes:
        ax.grid(True)
        ax.set_axisbelow(True)
    out.figure(fig, "regimes")


PANELS = {
    ("FD001", "XGBoost"): (
        ["max_depth", "learning_rate"],
        [(d, r) for d in (3, 4, 5, 6, 8) for r in (0.03, 0.05, 0.1)],
    ),
    ("FD001", "LSTM"): (["hidden", "dropout"], [(h, p) for h in (32, 64, 128) for p in (0.1, 0.3)]),
    ("FD001", "Transformer"): (["width"], [(32,), (64,)]),
    ("FD004", "XGBoost"): (
        ["max_depth", "learning_rate"],
        [(d, r) for d in (4, 6, 8) for r in (0.03, 0.1)],
    ),
    ("FD004", "LSTM"): (["hidden"], [(64,), (128,)]),
    ("FD004", "Transformer"): (["width"], [(32,), (64,)]),
}
WINDOW_ROWS = {"FD001": [20, 30, 40], "FD004": [30, 40, 50]}


def column_label(keys: list[str], values: tuple) -> str:
    names = {
        "max_depth": "d{}",
        "learning_rate": "lr {}",
        "hidden": "{} u",
        "dropout": "p {}",
        "width": "w {}",
    }
    return "\n".join(names[k].format(f"{v:g}") for k, v in zip(keys, values, strict=True))


def search_figure(out: Writer) -> None:
    """Every setting of both searches: hold-out RMSE on top, 5-fold CV mean below."""
    search = table("cv_search")
    cell_w, cell_h = 0.405, 0.215
    height = 3.2
    fig = plt.figure(figsize=(TEXT, height))
    # left edge (inches) and top edge (inches from the top) of every panel
    layout = {
        ("FD001", "XGBoost"): (0.5, 0.18),
        ("FD001", "LSTM"): (0.5, 1.24),
        ("FD001", "Transformer"): (3.45, 1.24),
        ("FD004", "XGBoost"): (0.5, 2.3),
        ("FD004", "LSTM"): (3.45, 2.3),
        ("FD004", "Transformer"): (4.85, 2.3),
    }
    for (ds, model), (left, top) in layout.items():
        keys, columns = PANELS[(ds, model)]
        rows = [
            w for w in WINDOW_ROWS[ds] if not (ds == "FD001" and model == "Transformer" and w == 20)
        ]
        part = search[(search.dataset == ds) & (search.model == model)]
        values = search[search.dataset == ds].val_rmse
        low, high = values.min(), values.max()
        ax = fig.add_axes(
            [
                left / TEXT,
                1 - (top + cell_h * len(rows)) / height,
                cell_w * len(columns) / TEXT,
                cell_h * len(rows) / height,
            ]
        )
        ax.set(xlim=(0, len(columns)), ylim=(len(rows), 0))
        for r, window in enumerate(rows):
            for c, combo in enumerate(columns):
                mask = part.window == window
                for key, value in zip(keys, combo, strict=True):
                    mask &= np.isclose(part[key], value)
                row = part[mask]
                if len(row) != 1:
                    raise ValueError(f"expected one row for {ds} {model} {window} {combo}")
                row = row.iloc[0]
                shade = (row.val_rmse - low) / (high - low)
                ax.add_patch(Rectangle((c + 0.02, r + 0.03), 0.96, 0.94, color=BLUES(shade), lw=0))
                ink = "#ffffff" if shade > 0.85 else INK
                ax.text(
                    c + 0.5,
                    r + 0.34,
                    f"{row.val_rmse:.2f}",
                    ha="center",
                    va="center",
                    fontsize=6.4,
                    color=ink,
                )
                ax.text(
                    c + 0.5,
                    r + 0.72,
                    f"{row.cv_mean:.2f}",
                    ha="center",
                    va="center",
                    fontsize=5.6,
                    color=ink,
                    style="italic",
                )
                if row.chosen_holdout:
                    ax.add_patch(
                        Rectangle(
                            (c + 0.04, r + 0.05), 0.92, 0.90, fill=False, ec=INK, lw=1.4, zorder=4
                        )
                    )
                if row.chosen_cv and not row.chosen_holdout:
                    ax.add_patch(
                        Rectangle(
                            (c + 0.07, r + 0.09),
                            0.86,
                            0.82,
                            fill=False,
                            ec=INK,
                            lw=1.1,
                            ls=(0, (2, 1.2)),
                            zorder=4,
                        )
                    )
        ax.set_xticks(
            np.arange(len(columns)) + 0.5, [column_label(keys, combo) for combo in columns]
        )
        ax.set_yticks(np.arange(len(rows)) + 0.5, [str(w) for w in rows])
        ax.tick_params(length=0, pad=1.5, labelsize=6)
        if model == "XGBoost" or (ds, model) == ("FD001", "LSTM"):
            ax.set_ylabel("window", labelpad=2)
        for spine in ax.spines.values():
            spine.set_visible(False)
        count = len(rows) * len(columns)
        ax.set_title(
            f"{ds} {model} ({count} settings)", loc="left", pad=3, fontweight="bold", fontsize=6.8
        )
    key = [
        Rectangle((0, 0), 1, 1, fill=False, ec=INK, lw=1.4),
        Rectangle((0, 0), 1, 1, fill=False, ec=INK, lw=1.1, ls=(0, (2, 1.2))),
    ]
    fig.legend(
        key,
        ["chosen on the hold-out split", "best under 5-fold CV, if different"],
        loc="upper left",
        bbox_to_anchor=(4.72 / TEXT, 1 - 1.24 / height),
        frameon=False,
        handlelength=1.2,
        handleheight=1.2,
    )
    fig.text(
        4.77 / TEXT,
        1 - 1.68 / height,
        "Upper number: hold-out RMSE.\nLower, italic: 5-fold CV mean.\n"
        "Darker blue: higher hold-out error\n(one scale per dataset).",
        fontsize=6.3,
        color=SECOND,
        va="top",
        linespacing=1.4,
    )
    out.figure(fig, "search_grid")


def windows_figure(out: Writer) -> None:
    frame = table("extended_windows")
    fig, axes = plt.subplots(1, 2, figsize=(COLUMN, 1.55), layout="constrained")
    for ax, ds in zip(axes, ("FD001", "FD004"), strict=True):
        for j, model in enumerate(MODELS):
            part = frame[(frame.dataset == ds) & (frame.model == model)].sort_values("window")
            ax.errorbar(
                part.window + (j - 1) * 0.8,
                part.cv_mean,
                yerr=part.cv_std,
                color=COLOR[model],
                marker=MARKER[model],
                ls=LINE[model],
                ms=3.5,
                lw=1.2,
                elinewidth=0.7,
                capsize=1.5,
                label=model,
            )
        ax.set_xticks([30, 40, 50, 60, 70])
        ax.set_title(ds, loc="left", fontweight="bold")
        ax.set_xlabel("window (cycles)")
        ax.grid(True, axis="y")
        ax.set_axisbelow(True)
    axes[0].set_ylabel("CV validation RMSE")
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="outside upper center",
        ncols=3,
        frameon=False,
        handlelength=2.2,
    )
    out.figure(fig, "windows")


FACTOR_LABEL = {
    "subsample": "row sampling",
    "colsample_bytree": "feature sampling",
    "min_child_weight": "min child weight",
    "reg_lambda": "L2 on leaves",
    "layers": "layers",
    "dropout": "dropout",
    "lr": "learning rate",
    "batch_size": "batch size",
    "weight_decay": "weight decay",
    "heads": "heads",
}


def sensitivity_figure(out: Writer) -> None:
    frame = table("sensitivity")
    frame = frame[frame.factor != "baseline"]
    order = frame[frame.dataset == "FD001"][["model", "factor", "value"]].reset_index(drop=True)
    labels = [f"{FACTOR_LABEL[r.factor]} = {r.value:g}" for r in order.itertuples()]
    positions, y, previous = [], 0.0, None
    for r in order.itertuples():
        if previous is not None and r.model != previous:
            y += 1.3
        positions.append(y)
        y += 1
        previous = r.model
    fig, axes = plt.subplots(1, 2, figsize=(COLUMN, 2.8), sharey=True, layout="constrained")
    limit = np.ceil((frame.delta_mean.abs() + frame.delta_std).max() * 2) / 2
    for ax, ds in zip(axes, ("FD001", "FD004"), strict=True):
        part = frame[frame.dataset == ds].set_index(["model", "factor", "value"])
        for r, pos in zip(order.itertuples(), positions, strict=True):
            row = part.loc[(r.model, r.factor, r.value)]
            ax.errorbar(
                row.delta_mean,
                pos,
                xerr=row.delta_std,
                color=COLOR[r.model],
                marker=MARKER[r.model],
                ms=3,
                elinewidth=0.8,
                capsize=1.2,
                ls="none",
            )
        ax.axvline(0, color=INK, lw=0.7)
        ax.set_xlim(-limit, limit)
        ax.set_xticks([-1, 0, 1])
        ax.set_title(ds, loc="left", fontweight="bold")
        ax.grid(True, axis="x")
        ax.set_axisbelow(True)
    axes[0].set_yticks(positions, labels, fontsize=5.3)
    axes[0].tick_params(axis="y", length=0)
    axes[0].set_ylim(positions[-1] + 0.8, -0.8)
    fig.supxlabel("change in CV RMSE against the chosen value (cycles)", fontsize=7)
    handles = [
        Line2D([], [], color=COLOR[m], marker=MARKER[m], ls="none", ms=4, label=m) for m in MODELS
    ]
    fig.legend(handles=handles, loc="outside upper center", ncols=3, frameon=False)
    out.figure(fig, "sensitivity")


def training_figure(out: Writer) -> None:
    """Validation error against boosting rounds (shipped models) and epochs (stored logs)."""
    fig, axes = plt.subplots(1, 2, figsize=(COLUMN, 1.6), layout="constrained")
    styles = {"FD001": ("-", "#257de0"), "FD004": ("--", "#0e3d7e")}
    for ds, window in (("FD001", 40), ("FD004", 50)):
        raw = data.load_raw(ds, paths.data_dir())
        prepared = data.prepare(raw)
        _, val = data.holdout_split(raw.train.unit.unique())
        windows = data.make_windows(prepared.train, prepared.inputs, window)
        keep = np.isin(windows.unit, val) & (windows.end >= window - 1)
        features, truth = basic_features(windows.x[keep]), windows.y[keep]
        model = xgb.XGBRegressor()
        path = paths.RESULTS_DIR / "checkpoints" / "presentation2" / "xgboost"
        model.load_model(path / f"{ds}_XGBoost_seed42.json")
        total = model.get_booster().num_boosted_rounds()
        rounds = np.unique(np.r_[np.arange(5, total, 5), total])
        curve = [
            rmse(truth, np.clip(model.predict(features, iteration_range=(0, int(k))), 0, 125))
            for k in rounds
        ]
        best = int(model.best_iteration) + 1
        ls, color = styles[ds]
        axes[0].plot(rounds, curve, ls=ls, color=color, lw=1.2, label=f"{ds} (keeps {best})")
        axes[0].plot(best, np.interp(best, rounds, curve), "o", color=color, ms=3.5)
    axes[0].set(xlabel="trees", ylabel="validation RMSE", ylim=(9, 24))
    axes[0].legend(frameon=False, loc="upper right")
    axes[0].set_title("(a) XGBoost", loc="left")
    histories = json.loads((P2 / "logs" / "final_histories.json").read_text())
    for model in ("LSTM", "Transformer"):
        for seed in (42, 43, 44):
            history = np.array(histories[f"FD004_{model}_{seed}"])
            axes[1].plot(
                np.arange(1, len(history) + 1),
                history,
                color=COLOR[model],
                ls=LINE[model],
                lw=0.8,
                alpha=0.9,
                label=model if seed == 42 else None,
            )
            best = int(history.argmin())
            axes[1].plot(
                best + 1,
                history[best],
                MARKER[model],
                color=COLOR[model],
                ms=3.5,
                mec=INK,
                mew=0.5,
                zorder=4,
            )
    axes[1].set(xlabel="epoch", ylim=(15, 22))
    axes[1].set_title("(b) networks, FD004", loc="left")
    axes[1].legend(frameon=False, loc="upper right")
    for ax in axes:
        ax.grid(True)
        ax.set_axisbelow(True)
    out.figure(fig, "training")


def gains_figure(out: Writer) -> None:
    boot = table("bootstrap")
    stored = {
        key: {"gain": s["gain"], "low": s["lo"], "high": s["hi"]}
        for key, s in presentation()["bootstrap"].items()
    }
    groups = [
        (
            "Pre-declared (Presentation 2)",
            [
                (ds, m, stored[f"{ds}|{m}"])
                for ds in ("FD001", "FD004")
                for m in ("LSTM", "Transformer")
            ],
        )
    ]
    for study, title in (
        ("uniform_final", "One grid on all four subsets"),
        ("matched_size_final", "Cut to 80 fit engines"),
    ):
        keep = (boot.study == study) & (boot.engines == "all")
        part = boot[keep].sort_values(["dataset", "model"])
        groups.append(
            (title, [(r.dataset, r.model, r._asdict()) for r in part.itertuples(index=False)])
        )
    rows = sum(len(items) + 1 for _, items in groups)
    fig, ax = plt.subplots(figsize=(COLUMN, 0.155 * rows + 0.5), layout="constrained")
    y, ticks, names = 0, [], []
    for title, items in groups:
        ax.text(
            0.0,
            y,
            title,
            transform=ax.get_yaxis_transform(),
            fontsize=6.5,
            fontweight="bold",
            va="center",
            ha="left",
            bbox={"fc": "white", "ec": "none", "pad": 0.8},
        )
        y += 1
        for ds, model, stats in items:
            ax.plot(
                [stats["low"], stats["high"]],
                [y, y],
                color=COLOR[model],
                lw=2.2,
                solid_capstyle="round",
            )
            ax.plot(stats["gain"], y, MARKER[model], color=INK, ms=3.4)
            ticks.append(y)
            names.append(f"{ds} {model}")
            y += 1
    ax.axvline(0, color=INK, lw=0.7)
    ax.axvline(15, color="#dc3c3d", lw=0.9, ls="--")
    ax.set_yticks(ticks, names)
    ax.set_ylim(y - 0.4, -0.7)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("RMSE reduction against XGBoost (%), 95% interval")
    ax.text(15.6, y - 1.0, "15% rule", color="#dc3c3d", fontsize=6)
    ax.grid(True, axis="x")
    ax.set_axisbelow(True)
    out.figure(fig, "gains")


def number(value: float, digits: int = 2) -> str:
    return f"{value:,.{digits}f}"


def data_table(out: Writer) -> None:
    rows = []
    facts = {"FD001": (1, 1), "FD002": (6, 1), "FD003": (1, 2), "FD004": (6, 2)}
    for ds, (conditions, faults) in facts.items():
        raw = data.load_raw(ds, paths.data_dir())
        prepared = data.prepare(raw)
        life = raw.train.groupby("unit").cycle.max()
        history = raw.test.groupby("unit").cycle.max()
        rows.append(
            f"{ds} & {conditions} & {faults} & {raw.train.unit.nunique()} & "
            f"{raw.test.unit.nunique()} & {len(raw.train):,} & {life.min()}-{life.max()} & "
            f"{history.min()}-{history.max()} & {len(prepared.inputs)} \\\\"
        )
    out.latex("data", rows)


def test_table(out: Writer) -> None:
    summary = presentation()["summary"]
    rows = []
    for ds in ("FD001", "FD004"):
        base = summary[f"{ds}|XGBoost"]["test"]["RMSE"][0]
        for model in ("Mean-RUL predictor", "Linear regression", *MODELS):
            entry = summary[f"{ds}|{model}"]
            test, std = entry["test"]["RMSE"]
            spread = f" $\\pm$ {std:.2f}" if model in MODELS else ""
            gain = (
                "" if model not in ("LSTM", "Transformer") else f"${100 * (1 - test / base):+.1f}$"
            )
            name = {"Mean-RUL predictor": "Mean RUL", "Linear regression": "Linear regr."}
            rows.append(
                f"{ds if model == 'Mean-RUL predictor' else ''} & {name.get(model, model)} & "
                f"{entry['train']['RMSE'][0]:.2f} & {entry['val']['RMSE'][0]:.2f} & "
                f"{test:.2f}{spread} & {entry['test']['MAE'][0]:.2f} & "
                f"{number(entry['test']['NASA'][0], 0)} & {gain} \\\\"
            )
        if ds == "FD001":
            rows.append("\\midrule")
    out.latex("test", rows)


def study_table(out: Writer) -> None:
    uniform, matched = table("uniform_final"), table("matched_size_final")
    plain, rich = table("global_scaling_final"), table("rich_features_final")

    def cell(frame: pd.DataFrame, ds: str, model: str) -> str:
        row = frame[(frame.dataset == ds) & (frame.model == model)]
        if row.empty:
            return "--"
        return f"{row.rmse_mean.iloc[0]:.2f} $\\pm$ {row.rmse_std.iloc[0]:.2f}"

    rows = ["\\multicolumn{5}{l}{\\textit{Per-condition scaling, all fit engines}} \\\\"]
    for ds in ("FD001", "FD002", "FD003", "FD004"):
        fit = int(uniform[uniform.dataset == ds].n_fit_engines.iloc[0])
        rows.append(
            f"{ds} ({fit}) & {cell(uniform, ds, 'XGBoost')} & {cell(rich, ds, 'XGBoost')} & "
            f"{cell(uniform, ds, 'LSTM')} & {cell(uniform, ds, 'Transformer')} \\\\"
        )
    rows.append(
        "\\midrule\\multicolumn{5}{l}{\\textit{Per-condition scaling, 80 fit engines}} \\\\"
    )
    for ds in ("FD002", "FD004"):
        rows.append(
            f"{ds} (80) & {cell(matched, ds, 'XGBoost')} & -- & "
            f"{cell(matched, ds, 'LSTM')} & {cell(matched, ds, 'Transformer')} \\\\"
        )
    rows.append(
        "\\midrule\\multicolumn{5}{l}{\\textit{Global scaling plus settings, re-tuned}} \\\\"
    )
    for ds in ("FD002", "FD004"):
        fit = int(plain[plain.dataset == ds].n_fit_engines.iloc[0])
        rows.append(
            f"{ds} ({fit}) & {cell(plain, ds, 'XGBoost')} & -- & "
            f"{cell(plain, ds, 'LSTM')} & {cell(plain, ds, 'Transformer')} \\\\"
        )
    out.latex("study", rows)


def short_table(out: Writer) -> None:
    split, boot = table("short_history_split"), table("bootstrap")
    adapted = table("padding_test")
    adapted = adapted[(adapted.model == "XGBoost") & (adapted.variant != "unchanged")]

    def interval(ds: str, model: str, engines: str) -> str:
        row = boot[
            (boot.study == "uniform_final")
            & (boot.dataset == ds)
            & (boot.model == model)
            & (boot.engines == engines)
        ].iloc[0]
        return f"${row.gain:+.1f}$ [{row.low:.1f}, {row.high:.1f}]"

    rows = []
    for ds in ("FD002", "FD004"):
        part = split[(split.study == "uniform_final") & (split.dataset == ds)].set_index("model")
        first = part.loc["XGBoost"]
        rows.append(
            f"\\multicolumn{{5}}{{l}}{{\\textit{{{ds}: {int(first.engines_short)} padded, "
            f"{int(first.engines - first.engines_short)} other engines}}}} \\\\"
        )
        for model in MODELS:
            row = part.loc[model]
            gains = (
                "-- & --"
                if model == "XGBoost"
                else f"{interval(ds, model, 'all')} & {interval(ds, model, 'full_window')}"
            )
            rows.append(
                f"{model} & {row.rmse_short:.2f} & {row.rmse_full_window:.2f} & {gains} \\\\"
            )
        for _, row in adapted[adapted.dataset == ds].iterrows():
            rows.append(
                f"XGBoost, adapted & {row.rmse_short:.2f} & {row.rmse_full_window:.2f} & "
                "-- & -- \\\\"
            )
        if ds == "FD002":
            rows.append("\\midrule")
    out.latex("short", rows)


def setting_text(row: pd.Series) -> str:
    parts = [f"W{int(row.window)}"]
    if row.model == "XGBoost":
        parts += [f"d{int(row.max_depth)}", f"lr {row.learning_rate:g}"]
    elif row.model == "LSTM":
        parts += [f"{int(row.hidden)} units", f"p {row.dropout:g}"]
    else:
        parts += [f"width {int(row.width)}"]
    return ", ".join(parts)


def choice_table(out: Writer) -> None:
    search = table("cv_search")
    rows = []
    for ds in ("FD001", "FD004"):
        for model in MODELS:
            part = search[(search.dataset == ds) & (search.model == model)]
            held = part[part.chosen_holdout].iloc[0]
            best = part[part.chosen_cv].iloc[0]
            rank = int(held.cv_rank)
            rows.append(
                f"{ds} & {model} & {setting_text(held)} & {held.cv_mean:.2f} $\\pm$ "
                f"{held.cv_std:.2f} & {rank}/{len(part)} & "
                f"{'same' if held.chosen_cv else setting_text(best)} & "
                f"{best.cv_mean:.2f} $\\pm$ {best.cv_std:.2f} \\\\"
            )
    out.latex("choice", rows)


def edge_table(out: Writer) -> None:
    path = paths.REPO_ROOT / "hardware" / "pico" / "edge_measured.json"
    measured = {(r["dataset"], r["model"]): r for r in json.loads(path.read_text())["results"]}

    def latency(ms: float) -> str:
        return f"{ms:.1f}\\,ms" if ms < 1000 else f"{ms / 1000:.1f}\\,s"

    rows = []
    for model in MODELS:
        a, b = measured[("FD001", model)], measured[("FD004", model)]
        rows.append(
            f"{model} & {latency(a['time per prediction, ms'])} & "
            f"{latency(b['time per prediction, ms'])} & {a['model KB']:.0f} & "
            f"{b['model KB']:.0f} \\\\"
        )
    out.latex("edge", rows)


STEPS = {
    "regimes": regimes_figure,
    "search": search_figure,
    "windows": windows_figure,
    "sensitivity": sensitivity_figure,
    "training": training_figure,
    "gains": gains_figure,
    "data_table": data_table,
    "test_table": test_table,
    "study_table": study_table,
    "short_table": short_table,
    "choice_table": choice_table,
    "edge_table": edge_table,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=paths.REPO_ROOT / "report")
    parser.add_argument("--only", nargs="*", choices=list(STEPS))
    args = parser.parse_args()
    out = Writer(args.report)
    for name in args.only or STEPS:
        STEPS[name](out)


if __name__ == "__main__":
    main()
