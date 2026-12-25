"""Loading the telemetry once and building (or reusing) the feature tables."""
from __future__ import annotations

import time

import pandas as pd

from src.config import minutes_file, restricted_dir
from src.feature_extraction.window_features import build_table
from src.preprocessing.cleaning import load_minutes

_CACHE: dict = {}


def jobs_raw(max_jobs_per_family: int = 0) -> dict:
    """All jobs of the minute table, in file order. With max_jobs_per_family > 0, only the first jobs of each family
    (used by smoke tests)."""
    key = ("raw", max_jobs_per_family)
    if key not in _CACHE:
        path = minutes_file()
        if not path.exists():
            raise FileNotFoundError(f"{path} not found. Run `python data/download_data.py` first (see data/README.md).")
        raw = load_minutes(path)
        if max_jobs_per_family:
            seen, keep = {}, {}
            for jid, j in raw.items():
                f = j["family"].iloc[0]
                if seen.get(f, 0) < max_jobs_per_family:
                    keep[jid] = j
                    seen[f] = seen.get(f, 0) + 1
            raw = keep
        _CACHE[key] = raw
    return _CACHE[key]


def feature_table(k: int, min_minutes: int, max_jobs_per_family: int = 0, need_more_than_k: bool = False,
                  only=None, tag: str | None = None, experiment: str = "experiment_1") -> pd.DataFrame:
    """Feature table for window k, cached as a restricted (job-level) file."""
    tag = tag or f"W{k}_min{min_minutes}" + (f"_sub{max_jobs_per_family}" if max_jobs_per_family else "") \
        + ("_alive" if need_more_than_k else "")
    path = restricted_dir(experiment) / f"features_{tag}.csv.gz"
    if path.exists():
        T = pd.read_csv(path, dtype={"job": str}, float_precision="round_trip").set_index("job")
        return T
    t = time.time()
    T = build_table(jobs_raw(max_jobs_per_family), k, min_minutes, need_more_than_k, only)
    T.to_csv(path)
    print(f"features {tag}: {len(T)} jobs, {time.time() - t:.0f} s", flush=True)
    return T
