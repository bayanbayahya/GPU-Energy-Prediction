"""Check that every expected output exists, is not empty, and that the published folders hold no job-level data."""
from __future__ import annotations

import sys

import pandas as pd

from src.config import FIGURES_DIR, RESULTS_DIR, TABLES_DIR

EXPECTED = {
    "experiment_1": ["summary_all_tests.csv", "per_family_metrics.csv", "test_b_cancellation.csv", "bootstrap_all.csv",
                     "fleet_all.csv.gz", "n_star_all.csv", "preset_rules.json", "kwp_200_jobs_per_day.json",
                     "truncation_test_summary.json", "split_checks.csv", "cost_of_methods.csv"],
    "experiment_2": ["scenario_summary.csv", "scenario_bootstrap.csv", "h4_result.json"],
    "experiment_3": ["coverage.csv", "fixed_per_seed_metrics.csv", "paired_mean_seed_errors.csv", "pv_mean_seed_metrics.csv", "leakage_sample_checks.csv", "fixed_status.csv"],
    "cost_benchmark": ["model_costs.csv", "model_costs.json"],
}
JOB_LEVEL_COLUMNS = {"job", "job_id", "jobid", "jobs_id", "id_job", "gid"}


def main():
    problems = []
    for exp, files in EXPECTED.items():
        for f in files:
            p = RESULTS_DIR / exp / f
            if not p.exists() or p.stat().st_size == 0:
                problems.append(f"missing or empty: {p.relative_to(RESULTS_DIR.parent)}")
    d = RESULTS_DIR / "experiment_3"
    if (d / "fixed_status.csv").exists():
        S = pd.read_csv(d / "fixed_status.csv")
        if len(S)!=42 or not (S.seeds_completed==5).all(): problems.append("incomplete four-window runs")
    if (d / "fixed_per_seed_metrics.csv").exists():
        M=pd.read_csv(d / "fixed_per_seed_metrics.csv")
        if len(M)!=315 or set(M.window_min)!={10,30,60,180}: problems.append("unexpected experiment 3 metrics")
    public = [p for p in list(RESULTS_DIR.rglob("*.csv")) + list(RESULTS_DIR.rglob("*.csv.gz"))
              if "restricted" not in p.relative_to(RESULTS_DIR).parts and p.stat().st_size > 1]
    for p in public + list(TABLES_DIR.glob("*.csv")):
        cols = set(pd.read_csv(p, nrows=1).columns)
        if cols & JOB_LEVEL_COLUMNS:
            problems.append(f"job-level column in a public file: {p.name}")
    n_fig = len(list(FIGURES_DIR.glob("*.pdf")))
    print(f"figures (PDF): {n_fig}; tables: {len(list(TABLES_DIR.glob('*.csv')))}")
    if problems:
        print("\n".join(problems))
        sys.exit(1)
    print("all expected outputs present; no job-level data in public folders")


if __name__ == "__main__":
    main()
