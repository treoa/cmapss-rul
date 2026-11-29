"""C-MAPSS loading, preprocessing, engine-level splits and sliding windows."""

import io
import urllib.request
import zipfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

SENSORS = [f"s{i}" for i in range(1, 22)]
SETTINGS = ["os1", "os2", "os3"]
COLUMNS = ["unit", "cycle", *SETTINGS, *SENSORS]
N_REGIMES = {"FD001": 1, "FD002": 6, "FD003": 1, "FD004": 6}
RUL_CAP = 125
# A sensor is kept if its standard deviation reaches this value inside at least one regime.
STD_THRESHOLD = 0.01

NASA_ZIP_URL = (
    "https://phm-datasets.s3.amazonaws.com/NASA/"
    "6.+Turbofan+Engine+Degradation+Simulation+Data+Set.zip"
)
MIRROR_URL = (
    "https://raw.githubusercontent.com/hankroark/Turbofan-Engine-Degradation/master/CMAPSSData/"
)
# (training engines, test engines) per subset. NASA's readme.txt lists the FD004 pair reversed.
ENGINES = {"FD001": (100, 100), "FD002": (260, 259), "FD003": (100, 100), "FD004": (249, 248)}


def _extract_members(payload: bytes, wanted: set[str], target: Path) -> None:
    """Pull the requested files out of a zip archive, following one level of nested zips."""
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        for name in archive.namelist():
            base = Path(name).name
            if base in wanted:
                (target / base).write_bytes(archive.read(name))
            elif name.endswith(".zip"):
                _extract_members(archive.read(name), wanted, target)


def download(target: Path, subsets: tuple[str, ...] = ("FD001", "FD002", "FD003", "FD004")) -> None:
    """Fetch the C-MAPSS text files from NASA (GitHub mirror as fallback) and count the engines."""
    target.mkdir(parents=True, exist_ok=True)
    wanted = {f"{kind}_{s}.txt" for s in subsets for kind in ("train", "test", "RUL")}
    missing = {f for f in wanted if not (target / f).exists()}
    if missing:
        try:
            with urllib.request.urlopen(NASA_ZIP_URL, timeout=120) as response:
                _extract_members(response.read(), missing, target)
        except OSError as error:
            print(f"NASA download failed ({error}); using the mirror")
        for name in sorted(f for f in missing if not (target / f).exists()):
            urllib.request.urlretrieve(MIRROR_URL + name, target / name)
    for subset in subsets:
        raw = load_raw(subset, target)
        found = (raw.train.unit.nunique(), raw.test.unit.nunique())
        if found != ENGINES[subset] or len(raw.test_rul) != found[1]:
            raise ValueError(f"{subset}: expected {ENGINES[subset]} engines, found {found}")
        print(f"{subset}: {found[0]} training and {found[1]} test engines")


@dataclass(frozen=True)
class Subset:
    name: str
    train: pd.DataFrame
    test: pd.DataFrame
    test_rul: np.ndarray


@lru_cache(maxsize=4)
def load_raw(name: str, data_dir: Path) -> Subset:
    def read(kind: str) -> pd.DataFrame:
        frame = pd.read_csv(data_dir / f"{kind}_{name}.txt", sep=r"\s+", header=None, names=COLUMNS)
        return frame.astype({c: float for c in SETTINGS + SENSORS})

    rul = pd.read_csv(data_dir / f"RUL_{name}.txt", header=None)[0].to_numpy(dtype=float)
    return Subset(name, read("train"), read("test"), rul)


@dataclass(frozen=True)
class Prepared:
    train: pd.DataFrame
    test: pd.DataFrame
    y_test: np.ndarray
    inputs: list[str]


def prepare(
    raw: Subset,
    fit_units: np.ndarray | None = None,
    scaling: str = "regime",
    cap: int = RUL_CAP,
) -> Prepared:
    """Scale the inputs and attach capped RUL labels.

    All statistics (regime centres, kept sensors, minima and maxima) come from the training
    engines in ``fit_units``; ``None`` means every training engine.

    ``scaling="regime"`` clusters the operating settings with k-means and min-max scales each
    sensor inside its cluster. ``scaling="global"`` uses one range per column over all flights
    and adds the three operating settings as inputs.
    """
    train, test = raw.train.copy(), raw.test.copy()
    reference = train if fit_units is None else train[train.unit.isin(fit_units)]

    if scaling == "regime":
        k = N_REGIMES[raw.name]
        if k > 1:
            clusters = KMeans(n_clusters=k, n_init=10, random_state=0)
            clusters.fit(reference[SETTINGS].to_numpy())
            for frame in (train, test):
                frame["regime"] = clusters.predict(frame[SETTINGS].to_numpy())
        else:
            train["regime"], test["regime"] = 0, 0
        reference = train if fit_units is None else train[train.unit.isin(fit_units)]
        spread = reference.groupby("regime")[SENSORS].std()
        inputs = [s for s in SENSORS if spread[s].max() >= STD_THRESHOLD]
        low = reference.groupby("regime")[inputs].min()
        span = (reference.groupby("regime")[inputs].max() - low).replace(0, 1.0)
        for frame in (train, test):
            offsets = low.loc[frame.regime].to_numpy()
            frame[inputs] = (frame[inputs].to_numpy() - offsets) / span.loc[frame.regime].to_numpy()
    elif scaling == "global":
        inputs = SETTINGS + [s for s in SENSORS if reference[s].std() >= STD_THRESHOLD]
        low = reference[inputs].min()
        span = (reference[inputs].max() - low).replace(0, 1.0)
        for frame in (train, test):
            frame[inputs] = (frame[inputs] - low) / span
    else:
        raise ValueError(f"unknown scaling {scaling!r}")

    life = train.groupby("unit").cycle.max()
    train["RUL"] = np.minimum(train.unit.map(life) - train.cycle, cap)
    return Prepared(train, test, np.minimum(raw.test_rul, cap), inputs)


def holdout_split(
    units: np.ndarray, fraction: float = 0.2, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """Split engine ids into (fit, validation); whole engines only."""
    order = np.array(sorted(units))
    np.random.RandomState(seed).shuffle(order)
    n_val = int(round(fraction * len(order)))
    return order[n_val:], order[:n_val]


def engine_folds(units: np.ndarray, n_folds: int = 5, seed: int = 0) -> list[np.ndarray]:
    """Partition engine ids into ``n_folds`` disjoint groups."""
    order = np.array(sorted(units))
    np.random.RandomState(seed).shuffle(order)
    return np.array_split(order, n_folds)


@dataclass(frozen=True)
class Windows:
    x: np.ndarray  # (windows, length, inputs)
    y: np.ndarray | None
    unit: np.ndarray
    end: np.ndarray  # zero-based cycle index of the last row in each window


def make_windows(
    frame: pd.DataFrame, inputs: list[str], length: int, last_only: bool = False
) -> Windows:
    """Cut fixed-length windows per engine.

    Engines shorter than ``length`` are padded at the front with their first row.
    With ``last_only`` each engine contributes the single window ending at its last cycle.
    """
    xs, ys, units, ends = [], [], [], []
    for unit, group in frame.groupby("unit"):
        values = group[inputs].to_numpy()
        labels = group["RUL"].to_numpy() if "RUL" in group else None
        pad = max(0, length - len(values))
        if pad:
            values = np.vstack([np.repeat(values[:1], pad, axis=0), values])
        stops = [len(values) - 1] if last_only else range(length - 1, len(values))
        for i in stops:
            xs.append(values[i - length + 1 : i + 1])
            units.append(unit)
            ends.append(i - pad)
            if labels is not None:
                ys.append(labels[i - pad])
    return Windows(
        np.array(xs, dtype=np.float32),
        np.array(ys, dtype=np.float32) if ys else None,
        np.array(units),
        np.array(ends),
    )


def truncated_windows(
    frame: pd.DataFrame, inputs: list[str], length: int, shortest: int
) -> Windows:
    """The windows labelled training engines would give as short test engines.

    Every engine is cut after ``shortest`` to ``length - 1`` cycles and padded as in
    :func:`make_windows`, one window per cut.
    """
    parts = [
        make_windows(engine.iloc[:cut], inputs, length, last_only=True)
        for _, engine in frame.groupby("unit")
        for cut in range(shortest, min(length, len(engine) + 1))
    ]
    return Windows(
        np.concatenate([p.x for p in parts]),
        np.concatenate([p.y for p in parts]),
        np.concatenate([p.unit for p in parts]),
        np.concatenate([p.end for p in parts]),
    )
