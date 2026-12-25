"""Experiment 1: generalization to unseen jobs (Test A), unseen families (Test B) and unseen model variants (Test C).

Run from the repository root:  python -m experiments.experiment_1_generalization.run

Stages (each is cached, so an interrupted run continues where it stopped):
  1. features of the first 10 minutes and the truncation (leakage) test
  2. predictions of every method, scheme, split and seed
  3. scores, per-family results, cancellation check, paired bootstrap
  4. fleet PV sizing with identical draws, N*, sensitivity
  5. the pre-set rules H7, H8, H9, H11
  6. PV size in kWp for 200 jobs a day; cost of every method
Job-level files are written to results/experiment_1/restricted/ (not for publication).
"""
from __future__ import annotations

import json
import pickle
import time

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import KFold, RandomizedSearchCV, cross_val_predict

from src.baselines.rules import BASELINES, baselines
from src.config import FAMILIES, SOLAR_DIR, environment_info, load_config, public_dir, restricted_dir
from src.data_access import feature_table, jobs_raw
from src.evaluation.metrics import EPS, score_frame
from src.evaluation.runner import MAIN_METHODS, long_rows, run_methods
from src.evaluation.splits import SCHEMES, check_split, splits
from src.feature_extraction.window_features import BASE_FEATS, truncation_test
from src.models.learners import ML, search_space
from src.solar_sizing.pv import draw, kwp, n_star, peak_sun_hours, pv_error
from src.statistical_analysis.bootstrap import cluster_boot, paired_boot

EXP = "experiment_1"
A_, B_, C_ = SCHEMES
MIXES = {"data mix": None, "equal families": {f: 1 / 6 for f in FAMILIES},
         "language-heavy": {"bert": .25, "distilbert": .25, "inception": .125, "resnet": .125, "unet": .125, "vgg": .125},
         "vision only": {"bert": 0, "distilbert": 0, "inception": .25, "resnet": .25, "unet": .25, "vgg": .25}}


def stage_features(cfg):
    T = feature_table(cfg["window_minutes"], cfg["min_minutes"], cfg["max_jobs_per_family"])
    out = public_dir(EXP) / "truncation_test_summary.json"
    if not out.exists():
        TR = truncation_test(jobs_raw(cfg["max_jobs_per_family"]), T.index, cfg["window_minutes"])
        TR.to_csv(restricted_dir(EXP) / "truncation_test.csv", index=False)
        leaks = TR["start_changed"] | (TR["features_changed"] != "")
        json.dump({"jobs_tested": int(len(TR)), "jobs_with_changed_start": int(TR.start_changed.sum()),
                   "jobs_with_changed_features": int((TR.features_changed != "").sum()), "passed": bool(not leaks.any())},
                  open(out, "w"), indent=1)
        assert not leaks.any(), "features use data after the window"
    assert T[BASE_FEATS].notna().all().all() and np.isfinite(T[BASE_FEATS]).all().all()
    fam = T.groupby("family").agg(jobs=("n_gpus", "size"), variants=("model", "nunique"), gpus_median=("n_gpus", "median"),
                                  minutes_median=("minutes", "median"), e_total_median=("e_total", "median"))
    fam.to_csv(public_dir(EXP) / "dataset_by_family.csv")
    return T


def stage_predictions(T, cfg):
    d = restricted_dir(EXP) / "predictions_by_seed"
    d.mkdir(exist_ok=True)
    for seed in range(cfg["n_seeds"]):
        out = d / f"seed{seed}.csv.gz"
        if out.exists():
            continue
        rows, params, checks, t_start = [], [], [], time.time()
        for scheme in SCHEMES:
            for split, te_idx in splits(T, scheme, seed, cfg["n_folds"]):
                tr, te = T.drop(te_idx), T.loc[te_idx]
                checks.append({"seed": seed, "scheme": scheme, "split": split, **check_split(tr, te, scheme)})
                preds, par, _ = run_methods(tr, te, BASE_FEATS, seed, cfg["n_trials"])
                params += [{"seed": seed, "scheme": scheme, "split": split, **p} for p in par]
                rows.append(long_rows(preds, te, seed=seed, scheme=scheme, split=split))
                print(f"seed {seed} {scheme} {split}: {len(te)} test jobs", flush=True)
        pd.concat(rows, ignore_index=True).to_csv(out, index=False)
        pd.DataFrame(params).to_csv(d / f"params_seed{seed}.csv", index=False)
        pd.DataFrame(checks).to_csv(d / f"splits_seed{seed}.csv", index=False)
        print(f"seed {seed} saved, {(time.time() - t_start) / 60:.1f} min", flush=True)
    P = pd.concat([pd.read_csv(d / f"seed{s}.csv.gz", dtype={"job": str}, float_precision="round_trip") for s in range(cfg["n_seeds"])], ignore_index=True)
    PARAMS = pd.concat([pd.read_csv(d / f"params_seed{s}.csv", float_precision="round_trip") for s in range(cfg["n_seeds"])], ignore_index=True)
    CHECKS = pd.concat([pd.read_csv(d / f"splits_seed{s}.csv") for s in range(cfg["n_seeds"])], ignore_index=True)
    PARAMS.to_csv(public_dir(EXP) / "best_params_and_calibration.csv", index=False)
    CHECKS.to_csv(public_dir(EXP) / "split_checks.csv", index=False)
    assert (P.groupby(["seed", "scheme", "model"]).job.nunique() == len(T)).all(), "a job is missing or repeated"
    P["e_first"] = P["job"].map(T["e_first"])
    AVG = P.groupby(["scheme", "model", "job"], sort=False).agg(
        true=("true", "first"), pred=("pred", "mean"), family=("family", "first"), variant=("variant", "first"),
        e_first=("e_first", "first")).reset_index()
    AVG.to_csv(restricted_dir(EXP) / "predictions_seed_mean.csv.gz", index=False)
    return P, AVG


def kind_of(model):
    if model in BASELINES:
        return "baseline"
    if model.endswith("_uncal"):
        return "ml_uncalibrated"
    return "two_step" if model == "two_step" else "ml"


def stage_scores(T, P, AVG, cfg):
    PS = P.groupby(["scheme", "model", "seed"]).apply(score_frame).reset_index()
    cols = ["MAE_kwh", "RMSE_kwh", "MAPE_pct", "Bias_pct", "MAPE_family_avg_pct"]
    S = PS.groupby(["scheme", "model"])[cols].agg(["mean", "std"])
    S.columns = [f"{a}_{b}" for a, b in S.columns]
    S = S.reset_index()
    S["kind"] = S["model"].map(kind_of)
    S.to_csv(public_dir(EXP) / "summary_all_tests.csv", index=False)

    FAM = P.groupby(["scheme", "model", "family", "seed"]).apply(score_frame).reset_index()
    FAMS = FAM.groupby(["scheme", "model", "family"]).agg(
        jobs=("n_jobs", "first"), MAE_kwh=("MAE_kwh", "mean"), MAE_sd=("MAE_kwh", "std"), MAPE_pct=("MAPE_pct", "mean"),
        MAPE_sd=("MAPE_pct", "std"), Bias_pct=("Bias_pct", "mean"), Bias_sd=("Bias_pct", "std")).reset_index()
    FAMS.to_csv(public_dir(EXP) / "per_family_metrics.csv", index=False)

    rows = []
    for m in MAIN_METHODS:
        f = FAMS[(FAMS.scheme == B_) & (FAMS.model == m)].set_index("family")
        pooled = S[(S.scheme == B_) & (S.model == m)].Bias_pct_mean.iloc[0]
        rows.append({"model": m, "pooled_bias_pct": pooled, "family_bias_min": f.Bias_pct.min(),
                     "family_bias_max": f.Bias_pct.max(), "families_over_5pct": int((f.Bias_pct > 5).sum()),
                     "families_under_minus5pct": int((f.Bias_pct < -5).sum()),
                     "families_within_5pct": int((f.Bias_pct.abs() <= 5).sum()),
                     "cancellation": bool((f.Bias_pct > 5).any() and (f.Bias_pct < -5).any()
                                          and abs(pooled) < f.Bias_pct.abs().min())})
    pd.DataFrame(rows).to_csv(public_dir(EXP) / "test_b_cancellation.csv", index=False)

    sel = lambda sc, m: AVG[(AVG.scheme == sc) & (AVG.model == m)].set_index("job")
    best = lambda sc, kinds: S[(S.scheme == sc) & S.kind.isin(kinds)].sort_values("MAPE_pct_mean").iloc[0]["model"]

    def boot(sc, a, b):
        x, y = sel(sc, a), sel(sc, b).loc[sel(sc, a).index]
        return paired_boot((x.pred - x.true).abs(), (y.pred - y.true).abs(), cfg["n_boot"], 0)

    def cboot(sc, a, b):
        """Resamples the 22 model variants: jobs of one variant share a campaign and their errors are correlated."""
        x, y = sel(sc, a), sel(sc, b).loc[sel(sc, a).index]
        return cluster_boot((x.pred - x.true).abs(), (y.pred - y.true).abs(), x.variant, 2000, 0)

    brows = []
    for sc in SCHEMES:
        bb = best(sc, ["baseline"])
        bm = best(sc, ["ml"])
        for m, v in [(m, bb) for m in ML + ["two_step"]] + [("two_step", bm)]:
            d, c = boot(sc, m, v), cboot(sc, m, v)
            brows.append({"scheme": sc, "model": m, "versus": v, "MAE_diff_kwh": d[0], "ci_low": d[1], "ci_high": d[2],
                          "cluster_ci_low": c[1], "cluster_ci_high": c[2]})
    pd.DataFrame(brows).to_csv(public_dir(EXP) / "bootstrap_all.csv", index=False)
    return S, boot, best


def stage_fleet(T, P, AVG, cfg):
    order = T.index.to_numpy()
    fam_arr, var_arr = T["family"].to_numpy(), T["model"].to_numpy()
    true_total = (T["e_first_true"] + T["e_rem"]).to_numpy()
    run = T["minutes"].to_numpy().astype(float)
    methods = MAIN_METHODS + [m + "_uncal" for m in ML]
    sizes, n_sim, days, n_seeds = cfg["fleet_sizes"], cfg["n_sim"], cfg["fleet_days"], cfg["n_seeds"]

    def matrix(df):
        w = df.pivot(index="job", columns="model", values="pred").loc[order, methods]
        return (T["e_first"].to_numpy()[:, None] + w.to_numpy()).T

    def record(rows, M, picks, **keys):
        e, _, _ = pv_error(true_total, M, picks)
        for i, m in enumerate(methods):
            rows.append({**keys, "model": m, "pv_err_mean": e[i].mean(), "pv_err_p2_5": np.percentile(e[i], 2.5),
                         "pv_err_p97_5": np.percentile(e[i], 97.5), "within_5pct": (np.abs(e[i]) <= 5).mean() * 100})

    rows, mats = [], {}
    for sc in SCHEMES:
        mats[(sc, "seed_mean")] = matrix(AVG[AVG.scheme == sc])
        for s in range(n_seeds):
            mats[(sc, f"seed{s}")] = matrix(P[(P.scheme == sc) & (P.seed == s)])
    kw = dict(families=fam_arr, variants=var_arr, runtime=run)
    for sc in SCHEMES:
        for source in ["seed_mean"] + [f"seed{s}" for s in range(n_seeds)]:
            for ds in (range(cfg["draw_seeds"]) if source == "seed_mean" else [0]):
                mixes = MIXES if (source == "seed_mean" and ds == 0) else {"data mix": None}
                for mix_name, mix in mixes.items():
                    for n in sizes:
                        rng = np.random.default_rng([ds, n, list(MIXES).index(mix_name)])
                        record(rows, mats[(sc, source)], draw(len(order), n_sim, days, n, rng, mix, **kw), scheme=sc,
                               source=source, draw_seed=ds, mix=mix_name, scenario="random", family="all", jobs_per_day=n)
        for scen in ["campaign", "long-job heavy", "short-job heavy"]:
            for n in sizes:
                rng = np.random.default_rng([0, n, 99])
                record(rows, mats[(sc, "seed_mean")], draw(len(order), n_sim, days, n, rng, scenario=scen, **kw),
                       scheme=sc, source="seed_mean", draw_seed=0, mix="data mix", scenario=scen, family="all",
                       jobs_per_day=n)
        for fi, f in enumerate(FAMILIES):
            pool = np.flatnonzero(fam_arr == f)
            if not len(pool):
                continue
            for n in sizes:
                rng = np.random.default_rng([0, n, 50 + fi])
                record(rows, mats[(sc, "seed_mean")], draw(len(order), n_sim, days, n, rng, pool=pool, **kw), scheme=sc,
                       source="seed_mean", draw_seed=0, mix="data mix", scenario="random", family=f, jobs_per_day=n)
    FLEET = pd.DataFrame(rows)
    FLEET.to_csv(public_dir(EXP) / "fleet_all.csv.gz", index=False)
    keys = ["scheme", "source", "draw_seed", "mix", "scenario", "family", "model"]
    NSTAR = FLEET.groupby(keys).apply(
        lambda x: n_star(sizes, x.sort_values("jobs_per_day").within_5pct.to_numpy())).rename("n_star").reset_index()
    NSTAR.to_csv(public_dir(EXP) / "n_star_all.csv", index=False)
    na = NSTAR[(NSTAR.scheme == A_) & (NSTAR.family == "all")]
    na[(na.mix == "data mix") & (na.scenario == "random")].assign(
        run=lambda d: d.source + "/draw" + d.draw_seed.astype(str)).pivot(index="model", columns="run", values="n_star") \
        .to_csv(public_dir(EXP) / "n_star_seed_sensitivity_test_a.csv")
    na[(na.source == "seed_mean") & (na.draw_seed == 0) & (na.scenario == "random")].pivot(
        index="model", columns="mix", values="n_star").to_csv(public_dir(EXP) / "n_star_mix_sensitivity_test_a.csv")
    na[(na.source == "seed_mean") & (na.draw_seed == 0) & (na.mix == "data mix")].pivot(
        index="model", columns="scenario", values="n_star").to_csv(public_dir(EXP) / "n_star_selection_sensitivity_test_a.csv")
    nb = NSTAR[(NSTAR.scheme == B_) & (NSTAR.source == "seed_mean") & (NSTAR.draw_seed == 0) & (NSTAR.mix == "data mix")
               & (NSTAR.scenario == "random")]
    nb.pivot(index="model", columns="family", values="n_star").to_csv(public_dir(EXP) / "test_b_family_n_star.csv")
    w = FLEET[(FLEET.scheme == B_) & (FLEET.source == "seed_mean") & (FLEET.draw_seed == 0) & (FLEET.mix == "data mix")
              & (FLEET.scenario == "random") & (FLEET.jobs_per_day == 200)]
    w.pivot(index="model", columns="family", values="within_5pct").to_csv(public_dir(EXP) / "test_b_family_within5_at200.csv")
    w.pivot(index="model", columns="family", values="pv_err_mean").to_csv(public_dir(EXP) / "test_b_family_pv_err_at200.csv")
    return FLEET, NSTAR


def stage_rules(T, S, boot, best, FLEET, NSTAR):
    main = NSTAR[(NSTAR.source == "seed_mean") & (NSTAR.draw_seed == 0) & (NSTAR.mix == "data mix")
                 & (NSTAR.scenario == "random") & (NSTAR.family == "all")]
    nsm = main.set_index(["scheme", "model"]).n_star

    def ml_vs_base(sc):
        bm, bb = best(sc, ["ml"]), best(sc, ["baseline"])
        s = S[S.scheme == sc].set_index("model")
        red = (1 - s.loc[bm, "MAPE_pct_mean"] / s.loc[bb, "MAPE_pct_mean"]) * 100
        d = boot(sc, bm, bb)
        p1, p2 = red >= 20, d[2] < 0
        return bm, bb, s, red, d, ("supported" if p1 and p2 else "partly supported" if p1 or p2 else "not supported")

    bm7, bb7, s7, red7, d7, v7 = ml_vs_base(A_)
    bm8, bb8, s8, red8, d8, v8 = ml_vs_base(C_)
    w200 = FLEET[(FLEET.scheme == A_) & (FLEET.source == "seed_mean") & (FLEET.draw_seed == 0) & (FLEET.family == "all")
                 & (FLEET.jobs_per_day == 200)]
    na_ml, na_rule = nsm[(A_, bm7)], nsm[(A_, "early_power_rule_cal")]
    mix_ok = w200[(w200.model == bm7) & (w200.scenario == "random")].set_index("mix").within_5pct
    pa = (not np.isnan(na_ml)) and (np.isnan(na_rule) or na_ml < na_rule)
    pb = bool((mix_ok >= 95).all())
    v9 = "supported" if pa and pb else "partly supported" if pa or pb else "not supported"
    d11 = boot(A_, "two_step", bm7)
    q1, q2 = s7.loc["two_step", "MAPE_pct_mean"] < s7.loc[bm7, "MAPE_pct_mean"], d11[2] < 0
    v11 = "supported" if q1 and q2 else "partly supported" if q1 or q2 else "not supported"
    i = lambda x: None if np.isnan(x) else int(x)
    R = {"H7": {"n_jobs": int(len(T)), "best_ml": bm7, "best_baseline": bb7,
                "MAPE_best_ml": round(s7.loc[bm7, "MAPE_pct_mean"], 2), "MAPE_best_baseline": round(s7.loc[bb7, "MAPE_pct_mean"], 2),
                "MAPE_reduction_pct": round(red7, 2), "MAE_diff_kwh": round(d7[0], 3), "ci_low": round(d7[1], 3),
                "ci_high": round(d7[2], 3), "verdict": v7},
         "H8": {"best_ml": bm8, "best_baseline": bb8, "MAPE_best_ml": round(s8.loc[bm8, "MAPE_pct_mean"], 2),
                "MAPE_best_baseline": round(s8.loc[bb8, "MAPE_pct_mean"], 2), "MAPE_reduction_pct": round(red8, 2),
                "MAE_diff_kwh": round(d8[0], 3), "ci_low": round(d8[1], 3), "ci_high": round(d8[2], 3), "verdict": v8},
         "H9": {"best_ml": bm7, "n_star_best_ml": i(na_ml), "n_star_rule_calibrated": i(na_rule),
                "within_5pct_200_by_mix": {k: round(v, 1) for k, v in mix_ok.items()}, "verdict": v9},
         "H11": {"MAPE_two_step": round(s7.loc["two_step", "MAPE_pct_mean"], 2), "MAPE_best_ml": round(s7.loc[bm7, "MAPE_pct_mean"], 2),
                 "best_ml": bm7, "MAE_diff_kwh": round(d11[0], 3), "ci_low": round(d11[1], 3), "ci_high": round(d11[2], 3),
                 "verdict": v11},
         "N_star_main": {f"{sc}|{m}": i(v) for (sc, m), v in nsm.items()}}
    json.dump(R, open(public_dir(EXP) / "preset_rules.json", "w"), indent=1)
    return R


def stage_kwp(T):
    pv = load_config("solar_pv")
    psh = {s: peak_sun_hours(SOLAR_DIR / f"irradiance_{pv['irradiance_year']}_hourly_{s}.csv") for s in pv["sites"]}
    daily = pv["reference_jobs_per_day"] * T["e_total"].mean()
    K = {"jobs_per_day": pv["reference_jobs_per_day"], "daily_gpu_kwh": daily, **{f"psh_{s}": v for s, v in psh.items()},
         **{f"kwp_{s}_pue{p}": kwp(daily, p, psh[s], pv["performance_ratio"]) for s in psh for p in pv["pue_sensitivity"]}}
    json.dump(K, open(public_dir(EXP) / "kwp_200_jobs_per_day.json", "w"), indent=1)
    return K


def stage_cost(T, cfg):
    te_idx = splits(T, A_, 0, cfg["n_folds"])[0][1]
    te, tr = T.loc[te_idx], T.drop(te_idx)
    cost = []
    for name in ML + ["two_step"]:
        y = np.log(tr["rem_minutes"]) if name == "two_step" else np.log(tr["e_rem"] + EPS)
        est, space = search_space(name, 0)
        s = RandomizedSearchCV(est, space, n_iter=cfg["n_trials"], cv=KFold(3, shuffle=True, random_state=0),
                               scoring="neg_mean_absolute_error", random_state=0, n_jobs=-1)
        t0 = time.perf_counter(); s.fit(tr[BASE_FEATS], y); t_tune = time.perf_counter() - t0
        model = clone(s.best_estimator_)
        t0 = time.perf_counter(); model.fit(tr[BASE_FEATS], y); t_fit = time.perf_counter() - t0
        t0 = time.perf_counter()
        cross_val_predict(clone(model), tr[BASE_FEATS], y, cv=KFold(3, shuffle=True, random_state=0))
        t_cal = time.perf_counter() - t0
        reps = []
        for _ in range(20):
            t0 = time.perf_counter(); model.predict(te[BASE_FEATS]); reps.append(time.perf_counter() - t0)
        cost.append({"model": name, "size_kb": len(pickle.dumps(model)) / 1024, "tuning_s": t_tune, "fit_s": t_fit,
                     "calibration_s": t_cal, "predict_ms_per_1000_jobs": np.median(reps) / len(te) * 1e6})
    for name in BASELINES:
        reps = []
        for _ in range(20):
            t0 = time.perf_counter(); baselines(tr, te, 0); reps.append(time.perf_counter() - t0)
        cost.append({"model": name, "size_kb": (tr["family"].nunique() + 2) * 8 / 1024, "tuning_s": 0.0,
                     "fit_s": np.median(reps), "calibration_s": 0.0, "predict_ms_per_1000_jobs": np.nan})
    pd.DataFrame(cost).to_csv(public_dir(EXP) / "cost_of_methods.csv", index=False)


def main():
    cfg = load_config("experiment_1")
    json.dump({**environment_info(), "config": cfg}, open(public_dir(EXP) / "environment.json", "w"), indent=1)
    t = time.time()
    T = stage_features(cfg)
    P, AVG = stage_predictions(T, cfg)
    S, boot, best = stage_scores(T, P, AVG, cfg)
    FLEET, NSTAR = stage_fleet(T, P, AVG, cfg)
    R = stage_rules(T, S, boot, best, FLEET, NSTAR)
    stage_kwp(T)
    stage_cost(T, cfg)
    print(json.dumps({k: R[k]["verdict"] for k in ["H7", "H8", "H9", "H11"]}))
    print(f"experiment 1 done in {(time.time() - t) / 60:.1f} min")


if __name__ == "__main__":
    main()
