"""Causal cleaning of the 1-minute GPU telemetry.

Input: the table written by `data/download_data.py`, one row per job, node file, GPU and minute, with the minute means of
power (W), GPU and memory utilization (%), memory used (MiB), temperature (°C) and the number of 100 ms readings that
went into the minute.

Cleaning (the corrected, causal version):

* completeness: a GPU minute is kept if it has at least 80 % of the median number of readings of that GPU's minutes up
  to and including it; the median starts from the logger's nominal 600 readings a minute, so a partial first minute is
  dropped. No later minute is used.
* job start `t0`: the first minute in which any GPU reaches 10 % utilization.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

COLS = ["power_w", "util_gpu", "util_mem", "mem_used", "temp"]
NOMINAL_READINGS = 600          # one reading every 100 ms
IDLE_UTIL_PCT = 10
COMPLETENESS = 0.8


def load_minutes(path) -> dict[str, pd.DataFrame]:
    """Read the minute table and split it by job, keeping the order in which jobs first appear in the file (the order
    fixes the cross-validation folds)."""
    ms = pd.read_csv(path, dtype={"job": str, "file": str})
    ms["gid"] = ms["file"].astype(str) + "_g" + ms["gpu_index"].astype(str)
    return {jid: j for jid, j in ms.groupby("job", sort=False)}


def gpu_tables(job: pd.DataFrame, causal: bool = True) -> dict[str, pd.DataFrame]:
    """One table per GPU with the minutes that pass the completeness rule.

    `causal=False` reproduces the earlier, superseded rule (median of the whole series); it is kept only so that the
    tests can show the difference."""
    out = {}
    for gid, s in job.groupby("gid"):
        s = s.sort_values("minute")
        if causal:
            n = s["n_readings"].to_numpy()
            ref = pd.Series(np.r_[NOMINAL_READINGS, n]).expanding().median().to_numpy()[1:]
            s = s[n >= COMPLETENESS * ref]
        else:
            s = s[s["n_readings"] >= COMPLETENESS * s["n_readings"].median()]
        if len(s):
            out[gid] = s
    return out


def start_minute(gpus: dict[str, pd.DataFrame]) -> int | None:
    busy = [s.loc[s["util_gpu"] >= IDLE_UTIL_PCT, "minute"].min() for s in gpus.values()]
    busy = [b for b in busy if pd.notna(b)]
    return int(min(busy)) if busy else None


def truth_power(gpus: dict[str, pd.DataFrame], t0: int) -> np.ndarray:
    """Ground-truth job power (W) for every minute from t0 to the job's last minute, gaps inside a GPU series filled
    from both sides. Used only for targets, which may use the whole job."""
    t1 = int(max(s["minute"].max() for s in gpus.values()))
    grid = np.arange(t0, t1 + 1)
    p = []
    for s in gpus.values():
        w = s[s["minute"] >= t0].set_index("minute")["power_w"]
        if w.empty:
            continue
        p.append(w.reindex(np.arange(w.index.min(), w.index.max() + 1)).interpolate(limit_area="inside")
                 .reindex(grid).to_numpy())
    return np.nansum(np.vstack(p), axis=0)
