# Experiment 3 — four observation windows (1,485-job common cohort)

Scope: Test A only, 10/30/60/180 minutes; fixed hyperparameters copied from the preceding fixed-configuration protocol; five stratified outer folds and seeds 0–4, three training-only inner folds for calibration. No new hyperparameter search. The practical evaluation is not part of this rerun. All nine methods are retained; the same-target comparison is supplementary. Main comparison: 180 per-seed method-window records; supplementary: 135; 210 distinct frame/method-group/seed checkpoints (four baselines grouped together).

The 180-minute extended-input arm reuses the prior practical-evaluation checkpoints, which use the exact same 1,485 jobs, configurations and seeds. The other arms were fitted for the revised cohort. Previously reconstructed minute-level feature tables were reused. The 10-minute table matched the original supplied features to 3.64e-12 maximum absolute difference in checked columns. Rechecked 72 family-stratified jobs at all four windows against supplied minute telemetry, including truncation: zero mismatches in 288 checks. This is not a fresh download/reconstruction from original 100-ms telemetry. The checks do not establish that historical hyperparameter selection was independent of all test labels; the prior fixed settings are exploratory. The change in cohort and windows was made after earlier experiments, not preregistered. The minimum 10-minute telemetry coverage is 10%, despite 100% median coverage; consider this a data-quality limitation.

Main reported errors are means of individual seed metrics, not errors of averaged predictions. fixed_per_seed_metrics.csv has individual MAE/RMSE/MAPE/bias and total-energy MAPE. fixed_seed_mean_metrics.csv contains both ensemble metrics and per-seed MAE/MAPE mean and SD; read the field names carefully. paired_mean_seed_errors.csv uses mean per-job absolute errors across seeds and 2,000 model-variant-cluster bootstrap draws; intervals are nominal 95%, unadjusted for multiple comparisons. fixed_paired.csv contains analogous ensemble comparisons. The 22 variants do not represent 22 independent training campaigns.

PV simulations: 1,000 shared draws with replacement, 30 days, 10/50/200 jobs/day; PUE 1.4, PR 0.8, PSH Jeddah 5.93, Holyoke 3.84. Use pv_mean_seed_metrics.csv and pv_per_seed.csv for mean per-seed reliability; fixed_pv.csv reports averaged-prediction ensemble reliability. This is simulated energy-equivalent sizing, not a chronological facility demand forecast.

Reproduce from the original Complete_Research_GitHub.zip source tree and authorized Complete_Research_Audit.zip/datasets directory. Run from the extracted repository root with the dependency environment installed. Use a fresh private cache directory, not the public repository. The runner can rebuild features and all arms without previous checkpoints.

```bash
export PYTHONPATH=.
python /path/to/run_experiment.py /path/to/authorized/datasets /path/to/private_cache fixed
python /path/to/summarize.py /path/to/private_cache /path/to/output fixed
python /path/to/verify_results.py /path/to/private_cache /path/to/output /path/to/authorized/datasets
```

The included execution log records interrupted/restarted runs; completion is verified by fixed_status.csv and record counts. FIT_WORKERS=4 by default. Do not publish private caches, individual predictions or restricted telemetry. This ZIP is an experiment supplement, not a standalone replacement for the original repository. No paper or presentation changes, and nothing pushed remotely.
