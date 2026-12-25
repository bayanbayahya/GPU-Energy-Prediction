"""Check the processed telemetry and the irradiance files before any experiment.

Usage (from the repository root):  python data/validate_data.py [--strict]

Checks: required files exist; the minute table has the expected columns and types, no missing keys, plausible ranges
(power 0 to 1,000 W per GPU, utilization 0 to 100 %, readings per minute 1 to 600+); jobs per family; and a canonical
SHA-256 of the sorted table (floats rounded to 6 decimals), which does not depend on gzip settings. The expected values
are those of the data used in the study (data/expected_minute_series.json). A different count or checksum is reported;
with --strict it stops the workflow.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import SOLAR_DIR, minutes_file  # noqa: E402

FLOATS = ["power_w", "util_gpu", "util_mem", "mem_used", "temp"]


def canonical_sha256(ms: pd.DataFrame, cols) -> str:
    c = ms[cols].sort_values(["job", "file", "gpu_index", "minute"]).copy()
    for k in FLOATS:
        c[k] = c[k].round(6)
    return hashlib.sha256(c.to_csv(index=False, float_format="%.6f").encode()).hexdigest()


def validate(strict=False) -> dict:
    exp = json.load(open(ROOT / "data" / "expected_minute_series.json"))
    report, problems = {}, []
    path = minutes_file()
    if not path.exists():
        raise SystemExit(f"missing {path}: run `python data/download_data.py` (see data/README.md)")
    ms = pd.read_csv(path, dtype={"job": str, "file": str})
    missing = [c for c in exp["columns"] if c not in ms.columns]
    if missing:
        raise SystemExit(f"columns missing: {missing}")
    if ms[["job", "file", "gpu_index", "minute"]].isna().any().any():
        problems.append("missing keys")
    if ms.duplicated(["job", "file", "gpu_index", "minute"]).any():
        problems.append("duplicate job/file/GPU/minute rows")
    ranges = {"power_w": (0, 1000), "util_gpu": (0, 100), "util_mem": (0, 100), "n_readings": (1, 10_000)}
    for c, (lo, hi) in ranges.items():
        bad = int(((ms[c] < lo) | (ms[c] > hi)).sum())
        report[f"{c}_out_of_range_rows"] = bad
        if bad:
            problems.append(f"{c}: {bad} rows outside [{lo}, {hi}]")
    report.update({"rows": len(ms), "jobs": int(ms["job"].nunique()),
                   "jobs_per_family": ms.groupby("family").job.nunique().to_dict(),
                   "gpu_series": int(ms.groupby(["job", "file", "gpu_index"]).ngroups),
                   "canonical_sha256": canonical_sha256(ms, exp["columns"])})
    for k in ["rows", "jobs", "jobs_per_family", "gpu_series", "canonical_sha256"]:
        report[f"{k}_matches_study"] = report[k] == exp[k]
        if not report[f"{k}_matches_study"]:
            problems.append(f"{k} differs from the data of the study: {report[k]} vs {exp[k]}")
    for site in ["holyoke", "jeddah"]:
        f = SOLAR_DIR / f"irradiance_2021_hourly_{site}.csv"
        if not f.exists():
            problems.append(f"missing {f}")
            continue
        irr = pd.read_csv(f)
        report[f"irradiance_{site}_hours"] = len(irr)
        if len(irr) != 8760 or irr["ghi_wm2"].isna().any():
            problems.append(f"{f.name}: expected 8,760 complete hours")
    report["problems"] = problems
    report["status"] = "ok" if not problems else "differences found"
    print(json.dumps(report, indent=1))
    if problems and strict:
        raise SystemExit(1)
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--strict", action="store_true")
    validate(ap.parse_args().strict)
