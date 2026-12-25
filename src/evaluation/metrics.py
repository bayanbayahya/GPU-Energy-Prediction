"""Error measures. Bias is total error over total truth (%), the definition used throughout the project."""
from __future__ import annotations

import numpy as np
import pandas as pd

EPS = 1e-3


def scores(true, pred, family=None) -> pd.Series:
    true, pred = np.asarray(true, float), np.asarray(pred, float)
    err = pred - true
    ape = np.abs(err) / np.clip(true, EPS, None)
    out = {"n_jobs": len(true), "MAE_kwh": np.abs(err).mean(), "RMSE_kwh": np.sqrt((err ** 2).mean()),
           "MAPE_pct": ape.mean() * 100, "Bias_pct": err.sum() / true.sum() * 100,
           "true_sum_kwh": true.sum(), "pred_sum_kwh": pred.sum()}
    if family is not None:
        out["MAPE_family_avg_pct"] = pd.Series(ape).groupby(np.asarray(family)).mean().mean() * 100
    return pd.Series(out)


def score_frame(d: pd.DataFrame) -> pd.Series:
    return scores(d["true"], d["pred"], d["family"] if "family" in d else None)
