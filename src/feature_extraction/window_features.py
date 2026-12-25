"""Features of the first K minutes of a job, built only from readings inside the window.

K = 10 reproduces the corrected 3,090-job study. Experiment 3 uses the same code with K = 10, 30, 60 and 180 minutes.
Inside the window, a gap between two readings of the same GPU is filled by linear interpolation, and a gap at the end
of the window keeps the last reading; nothing after minute t0 + K - 1 is read.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from src.preprocessing.cleaning import COLS, NOMINAL_READINGS, gpu_tables, start_minute, truth_power

FEATS_RAW = ["p_mean", "p_std", "p_min", "p_max", "p_slope", "p_per_gpu", "util_mean", "mem_util_mean",
             "mem_used_mean", "mem_used_max", "temp_mean", "temp_rise", "n_gpus", "e_first"]
LOG_FEATS = ["p_mean", "p_std", "p_min", "p_max", "n_gpus"]
BASE_FEATS = ["log_p_mean", "log_p_std", "log_p_min", "log_p_max", "slog_p_slope", "p_per_gpu", "util_mean",
              "mem_util_mean", "mem_used_mean", "mem_used_max", "temp_mean", "temp_rise", "log_n_gpus"]


def window(gpus: dict, t0: int, k: int):
    """Readings of minutes t0 .. t0+k-1, one row per GPU. Returns the stacked arrays, the number of GPUs seen in the
    window, the counts of interpolated and carried-forward minutes, and two quality measures: the share of window
    minutes in which at least one GPU has a kept reading, and the mean completeness (readings / 600) of kept minutes."""
    end, grid = t0 + k, np.arange(t0, t0 + k)
    stack, n_interp, n_locf, n_gpus = {c: [] for c in COLS}, 0, 0, 0
    seen, completeness = set(), []
    for s in gpus.values():
        w = s[(s["minute"] >= t0) & (s["minute"] < end)].set_index("minute")
        if w.empty:
            continue
        seen.update(w.index.tolist())
        completeness.extend((w["n_readings"] / NOMINAL_READINGS).tolist())
        w = w[COLS]
        full = w.reindex(np.arange(w.index.min(), end))
        inside = full.interpolate(limit_area="inside")
        n_interp += int((full["power_w"].isna() & inside["power_w"].notna()).sum())
        filled = inside.ffill()
        n_locf += int((inside["power_w"].isna() & filled["power_w"].notna()).sum())
        full = filled.reindex(grid)
        n_gpus += 1
        for c in COLS:
            stack[c].append(full[c].to_numpy())
    if n_gpus == 0:
        return None, 0, 0, 0, 0.0, np.nan
    A = {c: np.vstack(v) for c, v in stack.items()}
    return A, n_gpus, n_interp, n_locf, len(seen) / k, float(np.mean(completeness))


def features(A: dict, n_gpus: int, k: int) -> dict:
    power = np.nansum(A["power_w"], axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        util, mu = np.nanmean(A["util_gpu"], axis=0), np.nanmean(A["util_mem"], axis=0)
        mem, temp = np.nanmean(A["mem_used"], axis=0), np.nanmean(A["temp"], axis=0)
        m = np.arange(k)
        return {"p_mean": power.mean(), "p_std": pd.Series(power).std(), "p_min": power.min(), "p_max": power.max(),
                "p_slope": np.polyfit(m, power, 1)[0], "p_per_gpu": power.mean() / n_gpus,
                "util_mean": np.nanmean(util), "mem_util_mean": np.nanmean(mu), "mem_used_mean": np.nanmean(mem),
                "mem_used_max": np.nanmax(mem), "temp_mean": np.nanmean(temp), "temp_rise": temp[-1] - temp[0],
                "n_gpus": n_gpus, "e_first": power.sum() / 60 / 1000}


def prepare_job(job: pd.DataFrame, k: int, min_minutes: int = 30, need_more_than_k: bool = False) -> dict | None:
    """Features of the first k minutes and the targets after them. Returns None if the job has no start, is shorter
    than `min_minutes`, or (with `need_more_than_k`) ends within the window."""
    gpus = gpu_tables(job, causal=True)
    t0 = start_minute(gpus) if gpus else None
    if t0 is None:
        return None
    power = truth_power(gpus, t0)
    minutes = len(power)
    if minutes < min_minutes or (need_more_than_k and minutes <= k):
        return None
    A, n_gpus, n_interp, n_locf, coverage, completeness = window(gpus, t0, k)
    if A is None:
        return None
    f = features(A, n_gpus, k)
    rest = power[k:]
    f.update({"t0": t0, "e_first_true": power[:k].sum() / 60 / 1000, "e_rem": rest.sum() / 60 / 1000,
              "rem_minutes": len(rest), "minutes": minutes, "energy_kwh": power.sum() / 60 / 1000,
              "mean_power_w": power.mean(), "n_interp": n_interp, "n_locf": n_locf,
              "window_coverage": coverage, "window_completeness": completeness})
    return f


def add_derived(T: pd.DataFrame) -> pd.DataFrame:
    for c in LOG_FEATS:
        T["log_" + c] = np.log1p(T[c])
    T["slog_p_slope"] = np.sign(T["p_slope"]) * np.log1p(T["p_slope"].abs())
    T["e_total"] = T["e_first_true"] + T["e_rem"]
    T["p_rem_w"] = T["e_rem"] * 1000 * 60 / T["rem_minutes"].clip(lower=1)
    return T


def build_table(jobs_raw: dict, k: int, min_minutes: int = 30, need_more_than_k: bool = False,
                only: set | None = None) -> pd.DataFrame:
    rows = []
    for jid, j in jobs_raw.items():
        if only is not None and jid not in only:
            continue
        f = prepare_job(j, k, min_minutes, need_more_than_k)
        if f is not None:
            rows.append({"job": jid, "family": j["family"].iloc[0], "model": j["model"].iloc[0], **f})
    T = pd.DataFrame(rows).set_index("job")
    return add_derived(T)


def truncation_test(jobs_raw: dict, job_ids, k: int) -> pd.DataFrame:
    """Delete every reading from minute t0 + k on, rebuild the window features, and compare. A pipeline without
    leakage gives identical features and the same t0."""
    out = []
    for jid in job_ids:
        j = jobs_raw[jid]
        gpus = gpu_tables(j, causal=True)
        t0 = start_minute(gpus)
        full = features(*_win(gpus, t0, k), k)
        gpus_cut = gpu_tables(j[j["minute"] < t0 + k], causal=True)
        t0b = start_minute(gpus_cut) if gpus_cut else None
        if t0b is None:
            out.append({"job": jid, "k": k, "start_changed": True, "features_changed": "no start after truncation"})
            continue
        cut = features(*_win(gpus_cut, t0b, k), k)
        changed = [c for c in FEATS_RAW if not np.isclose(full[c], cut[c], rtol=1e-9, atol=1e-12, equal_nan=True)]
        out.append({"job": jid, "k": k, "start_changed": t0 != t0b, "features_changed": ";".join(changed)})
    return pd.DataFrame(out)


def _win(gpus, t0, k):
    A, n_gpus, *_ = window(gpus, t0, k)
    return A, n_gpus
