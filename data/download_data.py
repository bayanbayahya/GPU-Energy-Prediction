"""Download the labelled GPU jobs of the MIT Supercloud Dataset and build the 1-minute telemetry table.

Usage (from the repository root):
    python data/download_data.py                      # all three steps
    python data/download_data.py --step labels        # only the label file
    python data/download_data.py --step gpu           # GPU telemetry -> data/processed/minute_series_all.csv.gz
    python data/download_data.py --step solar         # irradiance -> data/solar/
    python data/download_data.py --min-active-minutes 11   # also keep jobs of 11 to 29 minutes (supplementary check)

Source: s3://mit-supercloud-dataset/datacenter-challenge/202201/ (release of January 2022, AWS region us-west-2,
public, no account needed). Licence of the data: CC BY-NC-ND 4.0 (see data/README.md). The script reads each raw GPU
file (100 ms readings), turns it into 1-minute means per GPU, and deletes the raw file at once, so it never needs more
than a few GB of disk. It can be stopped and started again: finished jobs are skipped.

This is the same procedure as the Colab notebooks that produced the data of the study
(supplementary/download_notebooks_colab/step2c_download_all_jobs.ipynb), rewritten as a script without Google Drive paths.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW, PROC, SOLAR = ROOT / "data" / "raw", ROOT / "data" / "processed", ROOT / "data" / "solar"
BUCKET, PREFIX = "mit-supercloud-dataset", "datacenter-challenge/202201/"
LABELS_KEY = PREFIX + "labelled_jobids.csv"
GPU_PREFIX = PREFIX + "gpu/"
COLS = ["timestamp", "gpu_index", "utilization_gpu_pct", "utilization_memory_pct", "memory_used_MiB",
        "temperature_gpu", "power_draw_W"]
IDLE_UTIL_PCT = 10
SITES = {"holyoke": (42.2043, -72.6162, "America/New_York"), "jeddah": (21.5433, 39.1728, "Asia/Riyadh")}


def s3_client():
    import boto3
    from botocore import UNSIGNED
    from botocore.config import Config
    return boto3.client("s3", region_name="us-west-2", config=Config(signature_version=UNSIGNED))


def family(model: str) -> str:
    m = model.lower()
    for f in ["distilbert", "bert", "inception", "resnet", "vgg"]:
        if m.startswith(f):
            return f
    return "unet" if m.startswith("u") and "-" in m else "other"


def step_labels(s3):
    RAW.mkdir(parents=True, exist_ok=True)
    dest = RAW / "labelled_jobids.csv"
    if not dest.exists():
        s3.download_file(BUCKET, LABELS_KEY, str(dest))
    lab = pd.read_csv(dest)
    lab["family"] = lab["model"].map(family)
    lab = lab[lab["family"] != "other"].copy()
    lab["id_job"] = lab["id_job"].astype(str)
    print("labelled jobs of the six families:", len(lab), lab["family"].value_counts().to_dict())
    return lab


def list_gpu_keys(s3, wanted: set) -> pd.DataFrame:
    path = RAW / "s3_gpu_keys.csv"
    if path.exists():
        return pd.read_csv(path, dtype={"id_job": str})
    rows = []
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=BUCKET, Prefix=GPU_PREFIX):
        for o in page.get("Contents", []):
            jid = os.path.basename(o["Key"]).split("-")[0]
            if jid in wanted:
                rows.append((jid, o["Key"], o["Size"]))
    keys = pd.DataFrame(rows, columns=["id_job", "key", "size"])
    keys.to_csv(path, index=False)
    return keys


def minute_means(path) -> pd.DataFrame:
    parts = []
    for ch in pd.read_csv(path, usecols=COLS, chunksize=2_000_000):
        ch["minute"] = (ch["timestamp"] // 60).astype("int64")
        g = ch.groupby(["gpu_index", "minute"])
        s = g[["power_draw_W", "utilization_gpu_pct", "utilization_memory_pct", "memory_used_MiB", "temperature_gpu"]].sum()
        s["n_readings"] = g.size()
        parts.append(s)
    s = pd.concat(parts).groupby(level=[0, 1]).sum()
    out = s.drop(columns="n_readings").div(s["n_readings"], axis=0)
    out.columns = ["power_w", "util_gpu", "util_mem", "mem_used", "temp"]
    out["n_readings"] = s["n_readings"]
    return out.reset_index()


def active_minutes(m: pd.DataFrame) -> int:
    best = 0
    for _, g in m.groupby(["file", "gpu_index"]):
        busy = g.loc[g["util_gpu"] >= IDLE_UTIL_PCT, "minute"]
        if len(busy):
            best = max(best, int(g["minute"].max() - busy.min() + 1))
    return best


def step_gpu(s3, lab, min_active):
    per_job = RAW / "minutes"
    tmp = RAW / "tmp"
    per_job.mkdir(parents=True, exist_ok=True)
    tmp.mkdir(parents=True, exist_ok=True)
    keys = list_gpu_keys(s3, set(lab["id_job"]))
    by_job = {j: list(zip(g["key"], g["size"])) for j, g in keys.groupby("id_job")}
    print("labelled jobs with GPU files:", len(by_job), "| raw size (GB):", round(keys["size"].sum() / 1e9, 1))
    prog_path = RAW / f"download_progress_min{min_active}.csv"
    prog = pd.read_csv(prog_path, dtype={"job": str}) if prog_path.exists() else pd.DataFrame(
        columns=["job", "family", "model", "status", "active_minutes", "n_gpus", "mb"])
    done, t0 = set(prog["job"]), time.time()
    for _, row in lab.sort_values("id_job").iterrows():
        jid = row["id_job"]
        if jid in done:
            continue
        mb = sum(s for _, s in by_job.get(jid, [])) / 1e6
        try:
            if jid not in by_job:
                status, act, ng = "no_files", 0, 0
            else:
                frames = []
                for key, _ in by_job[jid]:
                    dest = tmp / os.path.basename(key)
                    s3.download_file(BUCKET, key, str(dest))
                    m = minute_means(dest)
                    m["file"] = os.path.basename(key)[:-4].partition("-")[2] or "node"
                    frames.append(m)
                    dest.unlink()
                m = pd.concat(frames, ignore_index=True)
                m["job"], m["family"], m["model"] = jid, row["family"], row["model"]
                act, ng = active_minutes(m), m.groupby(["file", "gpu_index"]).ngroups
                status = "kept" if act >= min_active else "too_short"
                if status == "kept":
                    m.to_csv(per_job / f"{jid}.csv.gz", index=False)
        except Exception as e:                                    # network errors: retried on the next run
            status, act, ng = f"error: {type(e).__name__}", 0, 0
            for f in tmp.glob("*"):
                f.unlink()
        prog.loc[len(prog)] = [jid, row["family"], row["model"], status, act, ng, round(mb, 1)]
        prog.to_csv(prog_path, index=False)
        if len(prog) % 25 == 0:
            print(f"{len(prog)} jobs tried, {(time.time() - t0) / 60:.0f} min", flush=True)
    errors = prog["status"].str.startswith("error").sum()
    if errors:
        print(f"{errors} jobs failed; run the script again to retry them", file=sys.stderr)
        prog = prog[~prog["status"].str.startswith("error")]
        prog.to_csv(prog_path, index=False)
        return
    kept = sorted(prog.loc[prog["status"] == "kept", "job"])
    ms = pd.concat([pd.read_csv(per_job / f"{j}.csv.gz", dtype={"job": str, "file": str}) for j in kept], ignore_index=True)
    PROC.mkdir(parents=True, exist_ok=True)
    name = "minute_series_all.csv.gz" if min_active == 30 else f"minute_series_all_min{min_active}.csv.gz"
    ms.to_csv(PROC / name, index=False)
    prog[prog["status"] == "kept"].to_csv(PROC / name.replace("minute_series", "jobs").replace(".csv.gz", ".csv"), index=False)
    print("jobs:", ms["job"].nunique(), "| rows:", len(ms), "| written:", PROC / name)


def step_solar(year=2021):
    import requests
    SOLAR.mkdir(parents=True, exist_ok=True)
    for name, (lat, lon, tz) in SITES.items():
        url = ("https://archive-api.open-meteo.com/v1/archive"
               f"?latitude={lat}&longitude={lon}&start_date={year}-01-01&end_date={year}-12-31"
               f"&hourly=shortwave_radiation&timezone={tz}")
        r = requests.get(url, timeout=60)
        r.raise_for_status()
        h = r.json()["hourly"]
        d = pd.DataFrame({"time": h["time"], "ghi_wm2": h["shortwave_radiation"]})
        d.to_csv(SOLAR / f"irradiance_{year}_hourly_{name}.csv", index=False)
        daily = d.assign(date=pd.to_datetime(d["time"]).dt.date).groupby("date")["ghi_wm2"].sum() / 1000
        print(name, "| mean peak sun hours:", round(daily.mean(), 2), "| missing hours:", int(d["ghi_wm2"].isna().sum()))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--step", choices=["all", "labels", "gpu", "solar"], default="all")
    ap.add_argument("--min-active-minutes", type=int, default=30)
    a = ap.parse_args()
    if a.step in ("all", "solar"):
        step_solar()
    if a.step in ("all", "labels", "gpu"):
        s3 = s3_client()
        lab = step_labels(s3)
        if a.step in ("all", "gpu"):
            step_gpu(s3, lab, a.min_active_minutes)


if __name__ == "__main__":
    main()
