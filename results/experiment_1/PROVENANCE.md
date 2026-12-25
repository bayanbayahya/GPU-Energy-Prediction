# Provenance of the experiment 1 predictions

| Seeds | Source | Status |
|---|---|---|
| 0 | Re-executed from the minute series with this repository's code in a clean virtual environment built from `requirements.txt` | **Independently reproduced**: bit-identical to the saved predictions of the earlier audited run for all 13 method variants (120,510 rows) |
| 1 | Re-executed from the minute series with this repository's code in the build environment | **Independently reproduced**: bit-identical to the saved predictions for all 13 method variants (120,510 rows) |
| 2, 3, 4 | Predictions saved by the earlier audited run of the same pipeline (3,090 jobs, same splits, same settings), loaded into the runner's cache | **Verified from saved evidence**, not re-executed here |

Splits and the hyperparameters chosen by the search are identical for the re-executed seeds.

**Defect found and fixed during reproduction.** A first re-execution of seeds 0 and 1 in the build environment read the
cached feature table with pandas' default CSV parser, which changes the last digits of 14 % of the values (by at most
3.6e-12). Random forest breaks ties between equal feature values by their order, so its predictions moved slightly
(largest change 0.32 kWh for one job; MAPE per test within 0.07 points); ridge and MLP moved by less than 1e-10;
XGBoost and the baselines not at all. Every cache is now read with round-trip parsing
(`tests/test_cache_round_trip.py`), and re-execution reproduces the saved predictions exactly. The superseded
predictions are kept in the audit package.

Re-executing seeds 2 to 4 takes about one hour on two CPU cores: delete
`restricted/predictions_by_seed/seed{2,3,4}.csv.gz` and run `python -m experiments.experiment_1_generalization.run`.
Every aggregate result of experiment 1 is computed by this repository's code from the five seed files.
