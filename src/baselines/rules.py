"""Baselines: global median, family average, the early-power rule and its calibrated version.

All four are fitted on the training jobs of a fold only. Column names are passed in, so that the same code serves the
10-minute study (target `e_rem`, run time `rem_minutes`, power `p_mean`) and the longer windows of experiment 3.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

BASELINES = ["global_median", "family_average", "early_power_rule", "early_power_rule_cal"]


def rule(tr: pd.DataFrame, te: pd.DataFrame, target="e_rem", minutes="rem_minutes", power="p_mean") -> np.ndarray:
    """Early mean power of the test job x the median remaining minutes of its family in the training jobs (kWh)."""
    dur = te["family"].map(tr.groupby("family")[minutes].median()).fillna(tr[minutes].median()).to_numpy()
    return te[power].to_numpy() * dur / 60 / 1000


def baselines(tr, te, seed, target="e_rem", minutes="rem_minutes", power="p_mean"):
    out = {"global_median": np.full(len(te), tr[target].median()),
           "family_average": te["family"].map(tr.groupby("family")[target].mean()).fillna(tr[target].mean()).to_numpy(),
           "early_power_rule": rule(tr, te, target, minutes, power)}
    oof = np.zeros(len(tr))
    for a, b in KFold(3, shuffle=True, random_state=seed).split(tr):
        oof[b] = rule(tr.iloc[a], tr.iloc[b], target, minutes, power)
    ratio = float(tr[target].sum() / oof.sum())
    out["early_power_rule_cal"] = out["early_power_rule"] * ratio
    return out, ratio


def rule_minutes(tr, te, minutes="rem_minutes") -> np.ndarray:
    """The run-time estimate inside the rule: family median remaining minutes of the training jobs."""
    return te["family"].map(tr.groupby("family")[minutes].median()).fillna(tr[minutes].median()).to_numpy()
