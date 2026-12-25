"""Runs only when the licensed data are present (they are not part of the repository)."""
import pytest

from src.config import minutes_file


@pytest.mark.skipif(not minutes_file().exists(), reason="licensed telemetry not downloaded")
def test_real_data_match_the_study():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))
    from validate_data import validate
    r = validate()
    assert r["status"] == "ok", r["problems"]


@pytest.mark.skipif(not minutes_file().exists(), reason="licensed telemetry not downloaded")
def test_real_truncation_sample():
    from src.data_access import jobs_raw
    from src.feature_extraction.window_features import build_table, truncation_test
    raw = jobs_raw()
    ids = list(raw)[:60]
    T = build_table({k: raw[k] for k in ids}, 10, 30)
    TR = truncation_test(raw, T.index, 10)
    assert not TR.start_changed.any() and (TR.features_changed == "").all()
