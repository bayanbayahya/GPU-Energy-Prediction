"""Training and test assignments: Test A (unseen jobs), Test B (unseen families), Test C (unseen model variants)."""
from __future__ import annotations

import pandas as pd
from sklearn.model_selection import GroupKFold, StratifiedKFold

from src.config import FAMILIES

SCHEMES = ["test_a_unseen_jobs", "test_b_unseen_families", "test_c_unseen_models"]


def strata(T: pd.DataFrame, min_per_class: int = 5) -> pd.Series:
    """Family labels for stratification; families with fewer than `min_per_class` jobs share one stratum."""
    counts = T["family"].value_counts()
    small = counts[counts < min_per_class].index
    return T["family"].where(~T["family"].isin(small), "small_families")


def splits(T: pd.DataFrame, scheme: str, seed: int, n_folds: int = 5):
    """List of (split name, test job ids). Jobs not in the test set of a split are its training jobs."""
    if scheme == "test_a_unseen_jobs":
        sk = StratifiedKFold(n_folds, shuffle=True, random_state=seed)
        return [(f"fold{i+1}", T.index[te]) for i, (_, te) in enumerate(sk.split(T, strata(T)))]
    if scheme == "test_b_unseen_families":
        return [(f"holdout_{f}", T.index[T["family"] == f]) for f in FAMILIES if (T["family"] == f).any()]
    if scheme == "test_c_unseen_models":
        gk = GroupKFold(n_folds, shuffle=True, random_state=seed)
        return [(f"fold{i+1}", T.index[te]) for i, (_, te) in enumerate(gk.split(T, groups=T["model"]))]
    raise ValueError(scheme)


def check_split(tr, te, scheme) -> dict:
    c = {"n_train": len(tr), "n_test": len(te), "job_overlap": len(tr.index.intersection(te.index)),
         "family_overlap": len(set(tr.family) & set(te.family)), "variant_overlap": len(set(tr.model) & set(te.model))}
    assert c["job_overlap"] == 0, "a job is in both training and test"
    if scheme == "test_b_unseen_families":
        assert c["family_overlap"] == 0, "a family is in both training and test"
    if scheme == "test_c_unseen_models":
        assert c["variant_overlap"] == 0, "a model variant is in both training and test"
    return c
