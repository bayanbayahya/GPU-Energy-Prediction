"""Leakage tests: features at window K must use only readings of minutes t0 .. t0+K-1."""
import numpy as np
import pytest

from src.feature_extraction.window_features import FEATS_RAW, build_table, truncation_test, window, features
from src.preprocessing.cleaning import gpu_tables, start_minute
from tests.synthetic import jobs_dict, make_jobs


@pytest.fixture(scope="module")
def jobs():
    return jobs_dict(make_jobs())


@pytest.mark.parametrize("k", [10, 720])
def test_truncation_does_not_change_features(jobs, k):
    T = build_table(jobs, k, min_minutes=30, need_more_than_k=True)
    assert len(T) > 0
    TR = truncation_test(jobs, T.index, k)
    assert not TR.start_changed.any()
    assert (TR.features_changed == "").all(), TR[TR.features_changed != ""]


def test_changing_future_readings_does_not_change_features(jobs):
    jid = next(iter(jobs))
    j = jobs[jid].copy()
    t0 = start_minute(gpu_tables(j))
    before = features(*window(gpu_tables(j), t0, 10)[:2], 10)
    j.loc[j.minute >= t0 + 10, "power_w"] *= 5                    # change only the future
    j.loc[j.minute >= t0 + 10, "n_readings"] = 10
    after = features(*window(gpu_tables(j), t0, 10)[:2], 10)
    for c in FEATS_RAW:
        assert np.isclose(before[c], after[c], equal_nan=True), c


def test_old_rule_could_leak():
    """The superseded completeness rule used the whole series; the causal rule must not depend on later minutes."""
    df = make_jobs(n_per_family=2)
    j = jobs_dict(df)[df.job.iloc[0]]
    first = j.minute.min()
    late = j.minute > first + 20
    j2 = j.copy()
    j2.loc[late, "n_readings"] = 5000                             # later minutes with many readings
    a, b = gpu_tables(j, causal=True), gpu_tables(j2, causal=True)
    for g in a:
        early_a = a[g][a[g].minute <= first + 20].minute.tolist()
        early_b = b[g][b[g].minute <= first + 20].minute.tolist()
        assert early_a == early_b
