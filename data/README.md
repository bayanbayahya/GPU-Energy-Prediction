# Data

Nothing in `data/raw/` or `data/processed/` is part of this repository. The GPU telemetry may not be redistributed in
adapted form (licence below), so every user downloads it from the official source with `data/download_data.py`.

## 1. GPU telemetry: MIT Supercloud Dataset

| | |
|---|---|
| Source | Amazon Open Data Registry, <https://registry.opendata.aws/dcc/>; documentation <https://dcc.mit.edu/data> |
| Bucket | `s3://mit-supercloud-dataset/datacenter-challenge/202201/` (release of January 2022), region `us-west-2`, public (no AWS account: `--no-sign-request`) |
| Files used | `labelled_jobids.csv` (82,332 bytes in the bucket listing; job id and model name of the labelled jobs) and the per-job GPU files under `gpu/` whose job id is in that list (one CSV per job and node, 100 ms readings) |
| Columns read | `timestamp, gpu_index, utilization_gpu_pct, utilization_memory_pct, memory_used_MiB, temperature_gpu, power_draw_W` |
| Licence | CC BY-NC-ND 4.0. Cite: S. Samsi et al., "The MIT Supercloud Dataset," IEEE HPEC 2021, doi:10.1109/HPEC49654.2021.9622850 |
| Access | Open; questions to mit-dcc@mit.edu |

`python data/download_data.py --step labels --step gpu` (or simply `python data/download_data.py`):

1. downloads `labelled_jobids.csv` to `data/raw/` and keeps the six families BERT, DistilBERT, Inception, ResNet,
   U-Net, VGG (model names starting with `bert`, `distilbert`, `inception`, `resnet`, `vgg`, or `U<n>-<n>` for U-Net);
2. lists the GPU files of those jobs in the bucket (saved as `data/raw/s3_gpu_keys.csv`);
3. downloads each file, turns the 100 ms readings into 1-minute means per GPU (`n_readings` = readings in the minute),
   and deletes the raw file;
4. keeps a job if one of its GPUs is active (≥ 10 % utilization) for at least 30 minutes (`--min-active-minutes`);
5. writes `data/processed/minute_series_all.csv.gz` (jobs in ascending job-id order) and `data/processed/jobs_all.csv`.

Expected result (the data of the study): **3,107 jobs, 2,203,183 rows, 12,061 GPU series**; jobs per family
BERT 186, DistilBERT 171, Inception 484, ResNet 454, U-Net 1,252, VGG 560. The raw GPU files of these jobs are
several hundred GB in total; only one job is on disk at a time. The download took 2 to 3 hours on Google Colab.
`python data/validate_data.py` compares the counts and a canonical SHA-256 of the sorted table (floats rounded to
6 decimals, so independent of compression): `08256cbeee12fabd370e259904448d8a3e2dfdc62536e5f1d0e00bb0c2dbd0f5`.
The SHA-256 of our gzip file was `0e3b642c99989563580f7a2e13d2b911388bc386bf748e260bd504905591a61f` (a new download
may compress differently; the canonical checksum is what matters).

Supplementary check (not needed for the three experiments): `--min-active-minutes 11` keeps also the jobs of 11 to 29
minutes (3,297 jobs still running at minute 10) and writes `minute_series_all_min11.csv.gz`.

## 2. Solar irradiance: Open-Meteo Historical Weather API

| | |
|---|---|
| Source | <https://archive-api.open-meteo.com/v1/archive> (ERA5-based reanalysis) |
| Parameters | `hourly=shortwave_radiation` (global horizontal irradiance, W/m²), 2021-01-01 to 2021-12-31, local time |
| Sites | Holyoke, MA, USA (42.2043, −72.6162, America/New_York), where MIT Supercloud runs; Jeddah, Saudi Arabia (21.5433, 39.1728, Asia/Riyadh) |
| Files | `data/solar/irradiance_2021_hourly_holyoke.csv`, `data/solar/irradiance_2021_hourly_jeddah.csv` (8,760 hours each) |
| Licence | CC BY 4.0 (Open-Meteo); the two files are included here with attribution |
| SHA-256 | Holyoke `018019d80036444d7c3fd67f3a8929d49835fcf771d8462279647c0121bbb39d`, Jeddah `36d0be2773db53671d0d6e9a1c6ac4c470d1c1658a324ac24f14287ebd739666` (also in `data/expected_solar.json`) |

Peak sun hours = mean over days of the daily sum of hourly irradiance / 1,000 (kWh/m²/day).
`python data/download_data.py --step solar` downloads them again.

## 3. What may be published

| File | Publish? |
|---|---|
| `data/download_data.py`, `data/validate_data.py`, `data/expected_*.json` | yes |
| `data/solar/*.csv` | yes (CC BY 4.0, attribution above) |
| `data/raw/*`, `data/processed/*` | **no** (licensed data and adapted data) |
| `results/*/restricted/*` (features, predictions per job) | **no** (derived job-level data) |
