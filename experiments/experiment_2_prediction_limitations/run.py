"""Experiment 2: is the error of a single job driven by future power or by remaining run time?

Run from the repository root:  python -m experiments.experiment_2_prediction_limitations.run

Three diagnostic scenarios on the Test A folds (5 seeds) of the 3,090 jobs:
  1. early-power rule:  early mean power x family median remaining minutes of the training jobs
  2. known later power: true mean power after minute 10 x the same estimated remaining minutes
  3. known run time:    early mean power x the job's true remaining minutes
Scenarios 2 and 3 use information that does not exist at prediction time. They are diagnostics, not forecasting
methods, and must never be reported as such.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from src.config import environment_info, load_config, public_dir, restricted_dir
from src.data_access import feature_table
from src.statistical_analysis.bootstrap import paired_boot

EXP = "experiment_2"
SCEN = ["early_power_rule", "known_later_power", "known_run_time"]


def main():
    cfg = load_config("experiment_2")
    c1 = load_config("experiment_1")
    T = feature_table(c1["window_minutes"], c1["min_minutes"], c1["max_jobs_per_family"])
    rows = []
    for seed in range(cfg["n_seeds"]):
        for tr_i, te_i in StratifiedKFold(cfg["n_folds"], shuffle=True, random_state=seed).split(T, T["family"]):
            tr, te = T.iloc[tr_i], T.iloc[te_i]
            dur = te["family"].map(tr.groupby("family")["rem_minutes"].median()).to_numpy()
            rows.append(pd.DataFrame({
                "seed": seed, "job": te.index, "family": te["family"].values, "true": te["e_rem"].values,
                "est_minutes": dur, "true_minutes": te["rem_minutes"].values,
                "early_power_rule": te["p_mean"].values * dur / 60 / 1000,
                "known_later_power": te["p_rem_w"].values * dur / 60 / 1000,
                "known_run_time": te["p_mean"].values * te["rem_minutes"].values / 60 / 1000}))
    D = pd.concat(rows, ignore_index=True)
    D.to_csv(restricted_dir(EXP) / "diagnostic_predictions.csv.gz", index=False)

    ape = lambda d, c: (np.abs(d[c] - d["true"]) / d["true"]).mean() * 100
    per_seed = pd.DataFrame([{"seed": s, "scenario": c, "MAPE_pct": ape(g, c),
                              "MAE_kwh": np.abs(g[c] - g["true"]).mean(),
                              "Bias_pct": (g[c] - g["true"]).sum() / g["true"].sum() * 100}
                             for s, g in D.groupby("seed") for c in SCEN])
    summ = per_seed.groupby("scenario")[["MAPE_pct", "MAE_kwh", "Bias_pct"]].agg(["mean", "std"])
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    summ = summ.loc[SCEN].reset_index()

    M = D.groupby("job").agg(true=("true", "first"), **{c: (c, "mean") for c in SCEN})
    boots = []
    for c in SCEN[1:]:
        a_ape, b_ape = np.abs(M[c] - M.true) / M.true * 100, np.abs(M.early_power_rule - M.true) / M.true * 100
        d1 = paired_boot(a_ape, b_ape, cfg["n_boot"], 0)
        d2 = paired_boot(np.abs(M[c] - M.true), np.abs(M.early_power_rule - M.true), cfg["n_boot"], 0)
        boots.append({"scenario": c, "versus": "early_power_rule", "MAPE_diff_pp": d1[0], "MAPE_ci_low": d1[1],
                      "MAPE_ci_high": d1[2], "MAE_diff_kwh": d2[0], "MAE_ci_low": d2[1], "MAE_ci_high": d2[2]})
    B = pd.DataFrame(boots)

    ratio_time = T["rem_minutes"] / T["family"].map(T.groupby("family")["rem_minutes"].median())
    ratio_power = T["p_mean"] / T["p_rem_w"]
    r = summ.set_index("scenario").MAPE_pct_mean
    a_red = (1 - r["known_run_time"] / r["early_power_rule"]) * 100
    b_red = (1 - r["known_later_power"] / r["early_power_rule"]) * 100
    verdict = "supported" if a_red >= 50 and b_red < 20 else "not supported"
    H4 = {"n_jobs": int(len(T)), "MAPE": {k: round(v, 2) for k, v in r.items()},
          "MAPE_reduction_known_run_time_pct": round(a_red, 1), "MAPE_reduction_known_later_power_pct": round(b_red, 1),
          "early_to_later_power_ratio_median": round(float(ratio_power.median()), 3),
          "early_to_later_power_ratio_p10_p90": [round(float(ratio_power.quantile(q)), 3) for q in (.1, .9)],
          "true_to_family_median_run_time_p10_p90": [round(float(ratio_time.quantile(q)), 3) for q in (.1, .9)],
          "verdict_H4": verdict,
          "note": "known_later_power and known_run_time use information unavailable at prediction time (diagnostic only)"}
    summ.to_csv(public_dir(EXP) / "scenario_summary.csv", index=False)
    B.to_csv(public_dir(EXP) / "scenario_bootstrap.csv", index=False)
    json.dump(H4, open(public_dir(EXP) / "h4_result.json", "w"), indent=1)
    pd.DataFrame({"time_ratio": ratio_time.describe(percentiles=[.1, .25, .5, .75, .9]),
                  "power_ratio": ratio_power.describe(percentiles=[.1, .25, .5, .75, .9])}).to_csv(
        public_dir(EXP) / "ratio_distributions.csv")

    # where the best model is weak: error by how far a job's run time is from its family median (needs experiment 1)
    avg = restricted_dir("experiment_1") / "predictions_seed_mean.csv.gz"
    if avg.exists():
        A = pd.read_csv(avg, dtype={"job": str}, float_precision="round_trip")
        W = A[(A.scheme == "test_a_unseen_jobs") & A.model.isin(["xgboost", "early_power_rule", "early_power_rule_cal"])].copy()
        W["ratio"] = W["job"].map(ratio_time)
        W["group"] = pd.cut(W["ratio"], [0, 0.5, 2, np.inf], labels=["short (<0.5x)", "typical", "long (>2x)"])
        W["ape"] = np.abs(W.pred - W.true) / W.true * 100
        W["signed"] = (W.pred - W.true) / W.true * 100
        W.groupby(["model", "group"], observed=True).agg(jobs=("job", "size"), MAPE=("ape", "mean"),
                                                        median_signed_error=("signed", "median")).reset_index() \
            .to_csv(public_dir(EXP) / "error_by_run_time_group.csv", index=False)
    json.dump({**environment_info(), "config": cfg}, open(public_dir(EXP) / "environment.json", "w"), indent=1)
    print(summ.round(2).to_string(index=False)); print(B.round(2).to_string(index=False)); print(H4)


if __name__ == "__main__":
    main()
