"""Run the whole workflow from the downloaded data to the final tables and figures.

    python run_all.py                    # validate data, experiments 1-3, tables, figures, output check
    python run_all.py --skip-download    # (default) assumes data/processed and data/solar are filled
    python run_all.py --download         # first download the data (hours; see data/README.md)
    python run_all.py --only 3           # one experiment (1, 2 or 3), then tables and figures
    python run_all.py --smoke            # synthetic unit tests, no licensed data needed

Every experiment caches its stages in results/<experiment>/restricted/, so an interrupted run continues where it
stopped. Delete that folder to recompute from scratch.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SMOKE = {"GPUE_MAX_JOBS_PER_FAMILY": "120", "GPUE_N_SEEDS": "1", "GPUE_N_TRIALS": "2", "GPUE_N_SIM": "10",
         "GPUE_DRAW_SEEDS": "1", "GPUE_N_BOOT": "50", "GPUE_MIN_ELIGIBLE_JOBS": "10", "GPUE_MIN_FAMILIES": "1",
         "GPUE_MIN_JOBS_PER_FAMILY": "2", "GPUE_RESULTS_DIR": str(ROOT / "results_smoke")}


def step(name, cmd, env):
    print(f"\n=== {name}: {' '.join(cmd)}", flush=True)
    t = time.time()
    r = subprocess.run(cmd, cwd=ROOT, env=env)
    if r.returncode:
        sys.exit(f"{name} failed (exit {r.returncode})")
    print(f"=== {name} done in {(time.time() - t) / 60:.1f} min", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--only", choices=["1", "2", "3"])
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    env = dict(os.environ)
    if a.smoke:
        step("synthetic unit tests", [sys.executable,"-m","pytest","-q"], env)
        return
    py = sys.executable
    if a.download:
        step("download", [py, "data/download_data.py"], env)
    step("validate data", [py, "data/validate_data.py"] + ([] if a.smoke else ["--strict"]), env)
    runs = {"1": "experiments.experiment_1_generalization.run", "2": "experiments.experiment_2_prediction_limitations.run",
            "3": "experiments.experiment_3_observation_windows.run"}
    for k, mod in runs.items():
        if a.only and a.only != k:
            continue
        step(f"experiment {k}", [py, "-m", mod], env)
    if not a.smoke:
        step("tables and figures", [py, "-m", "src.reporting.make_outputs"], env)
        step("check outputs", [py, "-m", "src.reporting.verify_outputs"], env)


if __name__ == "__main__":
    main()
