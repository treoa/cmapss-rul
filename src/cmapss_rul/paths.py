"""Locations of configs, data and outputs.

Data and run outputs can be redirected with environment variables so that large files live
outside the source tree (for example on a cluster file system).
"""

import os
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "configs"
RESULTS_DIR = REPO_ROOT / "results"


def _from_env(name: str, default: Path) -> Path:
    return Path(os.environ[name]).expanduser() if name in os.environ else default


def data_dir() -> Path:
    return _from_env("CMAPSS_DATA_DIR", REPO_ROOT / "data" / "raw")


def runs_dir() -> Path:
    return _from_env("CMAPSS_RUNS_DIR", RESULTS_DIR / "runs")


def checkpoint_dir() -> Path:
    return _from_env("CMAPSS_CKPT_DIR", RESULTS_DIR / "checkpoints" / "retrained")


def load_config(name: str) -> dict[str, Any]:
    """Read ``configs/<name>.yaml``."""
    with open(CONFIG_DIR / f"{name}.yaml") as handle:
        return yaml.safe_load(handle)
