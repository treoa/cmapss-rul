import os

# torch, scikit-learn and XGBoost may each bring an OpenMP runtime (pip wheels on macOS), which
# can segfault when more than one thread is used. This has to run before they are imported.
os.environ["OMP_NUM_THREADS"] = "1"

from collections.abc import Callable  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from cmapss_rul import data  # noqa: E402

# Operating settings of the six flight conditions of FD002 and FD004.
CONDITIONS = np.array(
    [
        [0, 0.00, 100],
        [10, 0.25, 100],
        [20, 0.70, 100],
        [25, 0.62, 60],
        [35, 0.84, 100],
        [42, 0.84, 100],
    ]
)
FLAT_SENSOR = "s1"
# Constant inside every condition but at a different level in each.
STEP_SENSOR = "s5"


def _frame(lengths: list[int], n_conditions: int, rng: np.random.Generator) -> pd.DataFrame:
    parts = []
    for unit, length in enumerate(lengths, 1):
        condition = np.arange(length) % n_conditions
        settings = CONDITIONS[condition] + rng.normal(0, 1e-3, (length, 3)) * [1, 1, 0]
        sensors = rng.normal(0, 1, (length, len(data.SENSORS))) + 10 * condition[:, None]
        part = pd.DataFrame(sensors, columns=data.SENSORS)
        part[FLAT_SENSOR] = 5.0
        part[STEP_SENSOR] = 10.0 * condition
        part[data.SETTINGS] = settings
        part["unit"] = unit
        part["cycle"] = np.arange(1, length + 1)
        parts.append(part[data.COLUMNS])
    return pd.concat(parts, ignore_index=True)


@pytest.fixture
def make_subset() -> Callable[..., data.Subset]:
    """Factory for a synthetic subset laid out like the C-MAPSS files."""

    def build(name: str, train: tuple[int, ...] = (40, 50, 60, 45), test: tuple[int, ...] = (30,)):
        rng = np.random.default_rng(0)
        k = data.N_REGIMES[name]
        rul = np.linspace(20, 200, len(test))
        return data.Subset(name, _frame(list(train), k, rng), _frame(list(test), k, rng), rul)

    return build
