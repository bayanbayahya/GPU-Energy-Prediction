"""Fit every method on one training set and predict one test set."""
from __future__ import annotations

import pandas as pd

from src.baselines.rules import baselines, rule_minutes
from src.models.learners import ML, fit_ml, fit_two_step

MAIN_METHODS = ["global_median", "family_average", "early_power_rule", "early_power_rule_cal"] + ML + ["two_step"]


def run_methods(tr, te, feats, seed, n_trials, target="e_rem", minutes="rem_minutes", power="p_mean",
                methods=None):
    """Predictions of every method for `te` (dict name -> array), the fitted settings, and the run-time estimates of
    the rule and the two-step model (for the run-time analysis)."""
    methods = methods or MAIN_METHODS
    preds, params = {}, []
    base, r_rule = baselines(tr, te, seed, target, minutes, power)
    preds.update({k: v for k, v in base.items() if k in methods})
    params.append({"model": "early_power_rule_cal", "calibration_factor": r_rule})
    for name in ML:
        if name not in methods:
            continue
        p, p_raw, ratio, bp = fit_ml(name, tr, te, feats, seed, n_trials, target)
        preds[name], preds[name + "_uncal"] = p, p_raw
        params.append({"model": name, "calibration_factor": ratio, **{k: str(v) for k, v in bp.items()}})
    runtime = {"rule_minutes": rule_minutes(tr, te, minutes)}
    if "two_step" in methods:
        preds["two_step"], ratio, bp, pred_min = fit_two_step(tr, te, feats, seed, n_trials, target, minutes, power)
        params.append({"model": "two_step", "calibration_factor": ratio, **{k: str(v) for k, v in bp.items()}})
        runtime["two_step_minutes"] = pred_min
    return preds, params, runtime


def long_rows(preds: dict, te: pd.DataFrame, target="e_rem", **keys) -> pd.DataFrame:
    return pd.concat([pd.DataFrame({**keys, "model": name, "job": te.index, "family": te["family"].values,
                                    "variant": te["model"].values, "true": te[target].values, "pred": p})
                      for name, p in preds.items()], ignore_index=True)
