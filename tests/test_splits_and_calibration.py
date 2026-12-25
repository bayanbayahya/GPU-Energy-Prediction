"""Split integrity and that calibration and tuning use training jobs only."""
import numpy as np
import pandas as pd
import pytest

from src.baselines.rules import baselines
from src.evaluation.runner import run_methods
from src.evaluation.splits import SCHEMES, check_split, splits
from src.feature_extraction.window_features import BASE_FEATS, build_table
from tests.synthetic import jobs_dict, make_jobs


@pytest.fixture(scope="module")
def T():
    return build_table(jobs_dict(make_jobs(n_per_family=15)), 10, 30)


@pytest.mark.parametrize("scheme", SCHEMES)
def test_no_overlap(T, scheme):
    seen = []
    for _, te_idx in splits(T, scheme, 0):
        tr, te = T.drop(te_idx), T.loc[te_idx]
        check_split(tr, te, scheme)                               # asserts inside
        seen.extend(te_idx)
    assert sorted(seen) == sorted(T.index)                        # every job tested exactly once


def test_splits_are_reproducible(T):
    a = [list(x) for _, x in splits(T, "test_a_unseen_jobs", 3)]
    b = [list(x) for _, x in splits(T, "test_a_unseen_jobs", 3)]
    assert a == b


def test_test_labels_do_not_change_predictions(T):
    te_idx = splits(T, "test_a_unseen_jobs", 0)[0][1]
    tr, te = T.drop(te_idx), T.loc[te_idx]
    p1, _, _ = run_methods(tr, te, BASE_FEATS, 0, 2)
    te2 = te.copy()
    te2["e_rem"] = te2["e_rem"] * 100 + 7                         # scramble the test targets
    te2["rem_minutes"] = 1
    p2, _, _ = run_methods(tr, te2, BASE_FEATS, 0, 2)
    for k in p1:
        assert np.allclose(p1[k], p2[k]), k


def test_calibration_factor_from_training_only(T):
    te_idx = splits(T, "test_a_unseen_jobs", 0)[0][1]
    tr, te = T.drop(te_idx), T.loc[te_idx]
    _, r1 = baselines(tr, te, 0)
    te2 = te.copy(); te2["e_rem"] = 0.0
    _, r2 = baselines(tr, te2, 0)
    assert r1 == r2
