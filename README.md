# GPU Energy Prediction for Solar Energy Planning in AI Data Centers

Code and aggregate results for the three experiments of the paper. The experiments were repeated from the minute-level data, except seeds 2 to 4 of Experiment 1. The download and the reconstruction from raw 100 ms readings were **not** repeated. `documentation/RELEASE_VERIFICATION.md` lists what was checked.

## Main results
| Question | Result |
|---|---|
| RQ1, unseen jobs | XGBoost MAE 0.87 kWh against 1.18 for the early-power rule; MAPE 81.4 % against 99.0 % |
| RQ1, unseen variants and families | XGBoost MAPE 112.0 % and 143.1 %; for new families the rule is lower (115.5 %) |
| RQ2 | Knowing the remaining runtime cuts the rule's MAPE from 99.0 % to 4.1 %; knowing later power does not help (102.2 %) |
| RQ3, observation time | XGBoost MAE 1.094, 1.080, 1.080 and 1.083 kWh at 10, 30, 60 and 180 minutes; no significant gain. Two-step gains about 2 % at 30 and 60 minutes |
| RQ3, solar sizing | Within 5 % of the reference PV size in 99 % of draws at 50 jobs a day, for familiar workloads |

## Three experiments
1. Generalization: 3,090 jobs, first ten minutes, Tests A (unseen jobs), B (unseen families) and C (unseen variants), nine methods, existing nested tuning and calibration.
2. Prediction limitations: early-power rule versus two diagnostic oracles (true later mean power or remaining runtime); true future quantities are not deployable inputs.
3. Observation duration: 1,485 common jobs, four windows (10/30/60/180 minutes), Test A only, five family-stratified folds and five seeds; fixed model settings, no tuning search. Same-target comparison is supplementary. No new practical all-eligible-jobs analysis in the main paper. Solar simulations use a constant 30-day period; the independent variable is observation duration.

## Reproduce
Use Linux or WSL (the parallel feature runner uses fork-style multiprocessing). Use `requirements.txt` for Experiments 1 and 2. **Experiment 3 needs `requirements-experiment3.txt`** in a separate environment to return the paper's numbers, because XGBoost results depend on its version (`results/experiment_3/RERUNS.md`). Install, then obtain data from the official sources as described in `data/README.md`.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python run_all.py --smoke
python data/download_data.py
python data/validate_data.py --strict
python run_all.py --only 1
python run_all.py --only 2

# Experiment 3, with the versions used in the paper
python -m venv .venv3 && source .venv3/bin/activate
pip install -r requirements-experiment3.txt
python run_all.py --only 3
```

`python run_all.py` runs all three in one environment. Experiment 3 rebuilds the 10-minute input table and all longer windows from the minute telemetry; it does not require the previous audit ZIP or a saved model. Run `python -m src.reporting.make_outputs` to regenerate figures and tables from the included aggregate CSVs without restricted data. `src/reporting/paper_outputs.py` generates the paper's three figures (`paper_pipeline`, `paper_fleet`, `paper_diagnostic`) and the bodies of its two tables (`paper_generalization.tex`, `paper_observation.tex`). The costs in Table I come from `results/cost_benchmark/`. `python -m src.reporting.verify_outputs` checks expected outputs. Caches are in `results/*/restricted/`; delete these when inputs change. For Experiment 3, set `FIT_WORKERS` to control parallelism. The download streams about 64 GB and takes hours; tuning Experiment 1 is computationally expensive. Notebooks are launchers, not pre-executed output evidence. 

## Interpretation and limitations
Results in `results/experiment_3/fixed_per_seed_metrics.csv` and `pv_mean_seed_metrics.csv` are the primary reporting sources. Ensemble metrics in `fixed_seed_mean_metrics.csv` and `fixed_pv.csv` are distinct. Historical fixed hyperparameter selection independence has not been established; the revised observation experiment is exploratory. No external campaign validation. Retrospective eligibility and partial telemetry limit generalization. Simulated PV sizing is energy equivalence, not a full facility demand forecast or hourly solar dispatch. See `documentation/REPRODUCIBILITY.md` for verification scope.

## Data and publication
Do not publish raw or adapted MIT SuperCloud telemetry, feature tables, private caches, predictions by job or identifiers. Follow the provider's CC BY-NC-ND 4.0 terms. Solar data are included with attribution in `data/README.md`. Code licence is separate; verify author rights and third-party attribution before publishing.
