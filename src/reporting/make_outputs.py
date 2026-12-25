"""Tables (CSV and Markdown) and figures (PDF and PNG) from the aggregate results of the three experiments.

Run from the repository root:  python -m src.reporting.make_outputs
Reads only results/experiment_*/ (aggregate files), so it also runs on a published copy without licensed data.
"""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.config import FIGURES_DIR, RESULTS_DIR, TABLES_DIR  # noqa: E402

NAMES = {"global_median": "Global median", "family_average": "Family average", "early_power_rule": "Early-power rule",
         "early_power_rule_cal": "Calibrated rule", "ridge": "Ridge", "random_forest": "Random Forest",
         "xgboost": "XGBoost", "mlp": "MLP", "two_step": "Two-step"}
ORDER = list(NAMES)
SCHEME = {"test_a_unseen_jobs": "Test A: unseen jobs", "test_b_unseen_families": "Test B: unseen families",
          "test_c_unseen_models": "Test C: unseen variants"}
INK, MUTED, GRID = "#102c3b", "#546e7a", "#d5e1dd"
C3 = ["#007f79", "#316d9e", "#b85d46"]          # categorical, fixed order
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": INK,
                     "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False,
                     "savefig.dpi": 300, "pdf.fonttype": 42})


def save(fig, name):
    FIGURES_DIR.mkdir(exist_ok=True)
    fig.savefig(FIGURES_DIR / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIGURES_DIR / f"{name}.png", bbox_inches="tight")
    plt.close(fig)


def table(df, name, floatfmt=".2f"):
    TABLES_DIR.mkdir(exist_ok=True)
    df.to_csv(TABLES_DIR / f"{name}.csv", index=False)
    try:
        md = df.to_markdown(index=False, floatfmt=floatfmt)
    except ImportError:
        md = df.to_string(index=False)
    (TABLES_DIR / f"{name}.md").write_text(md + "\n")


def exp1():
    d = RESULTS_DIR / "experiment_1"
    if not (d / "summary_all_tests.csv").exists():
        return
    S = pd.read_csv(d / "summary_all_tests.csv")
    S = S[S.model.isin(ORDER)]
    t = S.pivot(index="model", columns="scheme", values="MAPE_pct_mean").loc[ORDER].reset_index()
    a = S[S.scheme == "test_a_unseen_jobs"].set_index("model").loc[ORDER]
    out = pd.DataFrame({"Method": [NAMES[m] for m in ORDER], "Test A MAE (kWh)": a.MAE_kwh_mean.values,
                        "Test A RMSE (kWh)": a.RMSE_kwh_mean.values, "Test A MAPE (%)": a.MAPE_pct_mean.values,
                        "Test A MAPE SD": a.MAPE_pct_std.values, "Test A bias (%)": a.Bias_pct_mean.values,
                        "Test C MAPE (%)": t["test_c_unseen_models"].values, "Test B MAPE (%)": t["test_b_unseen_families"].values})
    table(out, "table1_exp1_accuracy")
    F = pd.read_csv(d / "per_family_metrics.csv")
    fb = F[(F.scheme == "test_b_unseen_families") & F.model.isin(ORDER)].pivot(index="model", columns="family", values="Bias_pct").loc[ORDER]
    table(fb.reset_index().assign(model=lambda x: x.model.map(NAMES)).rename(columns={"model": "Method"}), "table2_exp1_test_b_bias_by_family", ".1f")
    R = json.load(open(d / "preset_rules.json"))
    table(pd.DataFrame([{"Rule": k, "Verdict": v["verdict"], **{kk: vv for kk, vv in v.items() if kk != "verdict" and not isinstance(vv, dict)}}
                        for k, v in R.items() if k.startswith("H")]), "table3_exp1_preset_rules")

    fig, ax = plt.subplots(figsize=(7, 3))
    x = np.arange(len(ORDER))
    for i, sc in enumerate(SCHEME):
        s = S[S.scheme == sc].set_index("model").loc[ORDER]
        ax.bar(x + (i - 1) * 0.27, s.MAPE_pct_mean, 0.25, yerr=s.MAPE_pct_std, color=C3[i], label=SCHEME[sc],
               error_kw={"elinewidth": 0.7, "ecolor": MUTED}, edgecolor="white", linewidth=0.5)
    ax.set_xticks(x, [NAMES[m] for m in ORDER], rotation=30, ha="right")
    ax.set_ylabel("MAPE of remaining energy (%)")
    ax.legend(ncol=3, loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=7.5, borderaxespad=0.2)
    top = float((S.set_index(["scheme", "model"]).MAPE_pct_mean + S.set_index(["scheme", "model"]).MAPE_pct_std).max())
    ax.set_ylim(0, top * 1.05)
    ax.set_title("Experiment 1: error per job by test (mean ± SD over 5 seeds)", loc="left", fontsize=9, color=INK, pad=20)
    save(fig, "fig1_exp1_mape_by_test")

    FL = pd.read_csv(d / "fleet_all.csv.gz")
    f = FL[(FL.scheme == "test_a_unseen_jobs") & (FL.source == "seed_mean") & (FL.draw_seed == 0) & (FL.mix == "data mix")
           & (FL.scenario == "random") & (FL.family == "all")]
    fig, ax = plt.subplots(figsize=(5, 3))
    for m, c in [("xgboost", C3[0]), ("early_power_rule_cal", C3[1]), ("family_average", MUTED), ("early_power_rule", C3[2])]:
        g = f[f.model == m].sort_values("jobs_per_day")
        ax.plot(g.jobs_per_day, g.within_5pct, marker="o", ms=3, lw=1.5, color=c, label=NAMES[m])
    ax.axhline(95, color=INK, lw=0.8, ls="--")
    ax.text(1.05, 96.5, "95 % target", fontsize=7, color=INK)
    ax.set_xscale("log")
    ticks = sorted(f.jobs_per_day.unique())
    ax.set_xticks(ticks, [str(int(t)) for t in ticks]); ax.minorticks_off()
    ax.set_xlabel("Jobs a day (30-day fleets, 100 simulations)")
    ax.set_ylabel("Simulations within ±5 % of true PV size (%)")
    ax.set_title("Experiment 1: fleet PV sizing, Test A", loc="left", fontsize=9, color=INK)
    ax.legend(fontsize=7, loc="center right")
    save(fig, "fig2_exp1_fleet_test_a")


def exp2():
    d = RESULTS_DIR / "experiment_2"
    if not (d / "scenario_summary.csv").exists():
        return
    S = pd.read_csv(d / "scenario_summary.csv")
    B = pd.read_csv(d / "scenario_bootstrap.csv")
    H = json.load(open(d / "h4_result.json"))
    lab = {"early_power_rule": "Early-power rule\n(deployable)", "known_later_power": "Known later power\n(diagnostic only)",
           "known_run_time": "Known run time\n(diagnostic only)"}
    out = S.assign(scenario=S.scenario.map(lambda s: lab[s].replace("\n", " ")))
    table(out, "table4_exp2_power_vs_runtime")
    table(B, "table5_exp2_bootstrap")
    fig, ax = plt.subplots(figsize=(5, 2.8))
    ax.bar(range(3), S.MAPE_pct_mean, yerr=S.MAPE_pct_std, color=[C3[1], MUTED, C3[0]], width=0.55,
           error_kw={"elinewidth": 0.7, "ecolor": INK})
    for i, v in enumerate(S.MAPE_pct_mean):
        ax.text(i, v + 3, f"{v:.1f} %", ha="center", fontsize=8, color=INK)
    ax.set_xticks(range(3), [lab[s] for s in S.scenario], fontsize=8)
    ax.set_ylabel("MAPE of remaining energy (%)")
    ax.set_title(f"Experiment 2: run time, not power, limits accuracy (H4 {H['verdict_H4']})", loc="left", fontsize=9, color=INK)
    save(fig, "fig3_exp2_power_vs_runtime")


def exp3():
    from src.reporting.paper_outputs import make
    make()

def main():
    exp1()
    exp2()
    exp3()
    print("tables:", sorted(p.name for p in TABLES_DIR.glob("*.csv")))
    print("figures:", sorted(p.name for p in FIGURES_DIR.glob("*.png")))


if __name__ == "__main__":
    main()
