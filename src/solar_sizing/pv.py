"""PV sizing and fleet simulations.

PV (kWp) = PUE x mean daily GPU energy / (peak sun hours x performance ratio). Peak sun hours are the mean daily sum of
hourly global horizontal irradiance (kWh/m2/day) of 2021 from the Open-Meteo archive.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def peak_sun_hours(csv_path) -> float:
    irr = pd.read_csv(csv_path, parse_dates=["time"])
    return float((irr.groupby(irr["time"].dt.date)["ghi_wm2"].sum() / 1000).mean())


def kwp(daily_kwh, pue, psh, pr):
    return daily_kwh * pue / (psh * pr)


def draw(n_jobs, n_sim, days, n_per_day, rng, mix=None, scenario="random", families=None, variants=None, runtime=None,
         pool=None):
    """Indices of jobs for n_sim simulations x days x n_per_day jobs (with replacement)."""
    pool = np.arange(n_jobs) if pool is None else pool
    shape = (n_sim, days, n_per_day)
    if scenario == "campaign":
        vars_, inv = np.unique(variants[pool], return_inverse=True)
        counts = np.bincount(inv)
        day_var = rng.choice(len(vars_), p=counts / counts.sum(), size=(n_sim, days))
        out = np.empty(shape, dtype=np.int64)
        for v in range(len(vars_)):
            m = day_var == v
            if m.any():
                out[m] = rng.choice(pool[inv == v], size=(m.sum(), n_per_day))
        return out
    if scenario in ("long-job heavy", "short-job heavy"):
        w = runtime[pool] if scenario == "long-job heavy" else 1 / runtime[pool]
        return pool[rng.choice(len(pool), p=w / w.sum(), size=shape)]
    if mix is None:
        return pool[rng.integers(0, len(pool), size=shape)]
    fams = list(mix)
    w = np.array([mix[f] for f in fams])
    fam_pick = rng.choice(len(fams), p=w / w.sum(), size=shape)
    out = np.empty(shape, dtype=np.int64)
    for i, f in enumerate(fams):
        m = fam_pick == i
        if m.any():
            out[m] = rng.choice(pool[families[pool] == f], size=m.sum())
    return out


def pv_error(true_total, pred_matrix, picks):
    """Relative PV error (%) per method and simulation: (mean daily predicted - mean daily true) / mean daily true.
    PUE, sun hours and performance ratio cancel."""
    et = true_total[picks].sum(2).mean(1)
    ep = pred_matrix[:, picks].sum(3).mean(2)
    return (ep - et) / et * 100, et, ep


def n_star(sizes, within):
    ok = np.asarray(within) >= 95
    for i, n in enumerate(sizes):
        if ok[i:].all():
            return n
    return np.nan
