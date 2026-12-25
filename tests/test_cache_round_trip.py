"""Cached job-level tables must read back bit for bit: tree models break ties by value order, so even a last-digit change
in a cached feature changes their predictions."""
import numpy as np
import pandas as pd

from src.feature_extraction.window_features import build_table
from tests.synthetic import jobs_dict, make_jobs


def test_feature_cache_reads_back_exactly(tmp_path):
    T = build_table(jobs_dict(make_jobs()), 10, min_minutes=30, need_more_than_k=False)
    p = tmp_path / "features.csv.gz"
    T.to_csv(p)
    R = pd.read_csv(p, dtype={"job": str}, float_precision="round_trip").set_index("job")
    num = T.select_dtypes("number").columns
    assert list(R.index) == list(T.index)
    assert np.array_equal(T[num].to_numpy(float), R[num].to_numpy(float), equal_nan=True)
