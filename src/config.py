"""Paths and settings shared by every experiment.

All paths are relative to the repository root, so the code runs from any checkout. Settings come from the YAML files in
`configs/`; nothing here depends on the machine that runs it.
"""
from __future__ import annotations

import json
import os
import platform
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "configs"
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
SOLAR_DIR = DATA_DIR / "solar"
RESULTS_DIR = Path(os.environ.get("GPUE_RESULTS_DIR", ROOT / "results"))
FIGURES_DIR = ROOT / "figures"
TABLES_DIR = ROOT / "tables"

FAMILIES = ["bert", "distilbert", "inception", "resnet", "unet", "vgg"]


def load_config(name: str) -> dict:
    """Read `configs/<name>.yaml`. Environment variables of the form GPUE_<KEY> override top-level keys (used by the
    smoke tests to shrink the runs)."""
    with open(CONFIG_DIR / f"{name}.yaml") as f:
        cfg = yaml.safe_load(f)
    for key in list(cfg):
        env = os.environ.get(f"GPUE_{key.upper()}")
        if env is not None:
            cfg[key] = type(cfg[key])(env) if not isinstance(cfg[key], (list, dict)) else json.loads(env)
    return cfg


def minutes_file() -> Path:
    """The 1-minute telemetry file written by `data/download_data.py` (override with GPUE_MINUTES_FILE)."""
    return Path(os.environ.get("GPUE_MINUTES_FILE", PROCESSED_DIR / "minute_series_all.csv.gz"))


def restricted_dir(experiment: str) -> Path:
    """Job-level outputs (derived from the licensed data) go here; the folder is excluded from version control."""
    d = RESULTS_DIR / experiment / "restricted"
    d.mkdir(parents=True, exist_ok=True)
    return d


def public_dir(experiment: str) -> Path:
    d = RESULTS_DIR / experiment
    d.mkdir(parents=True, exist_ok=True)
    return d


def environment_info() -> dict:
    import numpy, pandas, scipy, sklearn, xgboost
    return {"python": platform.python_version(), "numpy": numpy.__version__, "pandas": pandas.__version__,
            "scipy": scipy.__version__, "scikit-learn": sklearn.__version__, "xgboost": xgboost.__version__,
            "cpu_cores": os.cpu_count(), "platform": platform.platform()}
