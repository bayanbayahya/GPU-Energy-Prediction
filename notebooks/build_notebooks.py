"""Writes the four notebooks of this folder (run once; the notebooks are committed). Each notebook calls the same code
as run_all.py and shows only aggregate results, never job-level data."""
from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).resolve().parent
SETUP = """import os, sys, json
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()
os.chdir(ROOT); sys.path.insert(0, str(ROOT))
import pandas as pd
from IPython.display import Image, Markdown, display
pd.set_option('display.width', 200, 'display.max_columns', 40)"""


def nb(name, cells):
    n = nbf.v4.new_notebook()
    n.cells = [nbf.v4.new_markdown_cell(c[1]) if c[0] == "md" else nbf.v4.new_code_cell(c[1]) for c in cells]
    n.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nbf.write(n, HERE / name)


nb("00_dataset_preparation.ipynb", [
    ("md", "# 0. Dataset preparation\n\nChecks the downloaded telemetry against the data of the study, builds the 10-minute "
           "feature table with the causal cleaning, and runs the truncation (leakage) test on every job.\n\n"
           "Needs `data/processed/minute_series_all.csv.gz` (from `python data/download_data.py`). Job-level files go to "
           "`results/*/restricted/`, which is excluded from version control."),
    ("code", SETUP),
    ("code", "from data.validate_data import validate\nreport = validate()"),
    ("code", "from src.config import load_config\nfrom src.data_access import feature_table\n"
             "cfg = load_config('experiment_1')\nT = feature_table(cfg['window_minutes'], cfg['min_minutes'])\n"
             "print(len(T), 'jobs kept after cleaning (runs at least 30 minutes after its start)')\n"
             "T.groupby('family').agg(jobs=('n_gpus', 'size'), variants=('model', 'nunique'), gpus_median=('n_gpus', 'median'),\n"
             "                        hours_median=('minutes', lambda m: m.median() / 60), kwh_median=('e_total', 'median')).round(2)"),
    ("code", "print(json.load(open('results/experiment_1/truncation_test_summary.json')))"),
    ("code", "print('window coverage (share of minutes with a kept reading):', T.window_coverage.describe().round(3).to_dict())"),
])
nb("01_generalization.ipynb", [
    ("md", "# 1. Experiment 1: generalization (RQ1)\n\nTests A (unseen jobs), B (unseen families), C (unseen variants); nine "
           "methods; five seeds. Runs `experiments/experiment_1_generalization/run.py` (cached stages are reused)."),
    ("code", SETUP),
    ("code", "from experiments.experiment_1_generalization.run import main\nmain()"),
    ("code", "display(pd.read_csv('tables/table1_exp1_accuracy.csv').round(2))\n"
             "display(pd.read_csv('tables/table2_exp1_test_b_bias_by_family.csv').round(1))\n"
             "display(pd.read_csv('tables/table3_exp1_preset_rules.csv'))"),
    ("code", "display(pd.read_csv('results/experiment_1/test_b_cancellation.csv').round(1))\n"
             "display(pd.read_csv('results/experiment_1/bootstrap_all.csv').round(3))\n"
             "print(json.load(open('results/experiment_1/kwp_200_jobs_per_day.json')))"),
    ("code", "display(Image('figures/fig1_exp1_mape_by_test.png', width=700)); display(Image('figures/fig2_exp1_fleet_test_a.png', width=500))"),
])
nb("02_power_vs_runtime.ipynb", [
    ("md", "# 2. Experiment 2: power or run time? (RQ2)\n\nThe two oracle scenarios use the true later power or the true "
           "remaining run time. **They are diagnostics, not forecasting methods**: neither value exists at minute 10."),
    ("code", SETUP),
    ("code", "from experiments.experiment_2_prediction_limitations.run import main\nmain()"),
    ("code", "display(pd.read_csv('tables/table4_exp2_power_vs_runtime.csv').round(2)); display(pd.read_csv('tables/table5_exp2_bootstrap.csv').round(2))\n"
             "display(pd.read_csv('results/experiment_2/error_by_run_time_group.csv').round(1))"),
    ("code", "display(Image('figures/fig3_exp2_power_vs_runtime.png', width=500))"),
])
nb("03_observation_windows_solar_planning.ipynb", [
    ("md", "# 3. Experiment 3: observation duration and PV sizing (RQ3)\n\nWindows of 10 minutes, 12 hours, 3, 7, 14 and 30 days. "
           "Feasibility first; models only where the pre-set data requirements hold (protocol section 3.2). Test A only."),
    ("code", SETUP),
    ("code", "from experiments.experiment_3_observation_windows.run import main\nmain()"),
    ("code", "display(pd.read_csv('tables/table6_exp3_feasibility.csv'))\ndisplay(Image('figures/fig4_exp3_feasibility.png', width=500))"),
    ("code", "import glob\nfor f in sorted(glob.glob('results/experiment_3/decision_rules_W*.json')):\n    print(f); print(json.dumps(json.load(open(f)), indent=1))"),
    ("code", "for f in sorted(glob.glob('tables/table7_exp3_metrics_W*.csv')) + sorted(glob.glob('tables/table8_exp3_paired_statistics_W*.csv')) \\\n"
             "        + sorted(glob.glob('tables/table9_exp3_runtime_errors_W*.csv')) + sorted(glob.glob('tables/table11_exp3_representativeness_W*.csv')):\n"
             "    print(f); display(pd.read_csv(f).round(3))"),
    ("code", "for f in sorted(glob.glob('tables/table10_exp3_pv_sizing_xgboost_W*.csv')):\n    print(f); display(pd.read_csv(f).round(2))\n"
             "for f in sorted(glob.glob('figures/fig5_exp3_*.png')) + sorted(glob.glob('figures/fig6_exp3_*.png')):\n    display(Image(f, width=650))"),
])
print("notebooks written")
