# Reruns of Experiment 3

All 210 fits were repeated twice from the minute-level data. The files in `results/experiment_3/` are the ones the paper uses.

| Folder | Environment | Result compared with the paper's files |
|---|---|---|
| `rerun_recorded_versions/` | `requirements-experiment3.txt` (XGBoost 3.1.3, scikit-learn 1.8.0) | 300 of 315 per-seed MAE values identical; the other 15 differ by less than 0.0002 kWh. All of them use the 10-minute features, so last-digit differences in that table are the likely cause |
| `rerun_newer_versions/` | `requirements.txt` (XGBoost 3.4.1, scikit-learn 1.9.1) | Baselines, Ridge and MLP identical; Random Forest within 0.0003 kWh per seed; XGBoost and two-step differ by up to about 0.011 kWh per seed and 0.004 kWh in the five-seed mean |

The XGBoost version explains the second row: refitting with XGBoost 3.1.3 alone, other packages unchanged, returned the
paper's values. No XGBoost conclusion changes. One two-step interval is borderline: the three-hour same-target interval
is [-0.0550, 0.0018] kWh in the paper and [-0.0570, -0.0003] with the newer versions.
