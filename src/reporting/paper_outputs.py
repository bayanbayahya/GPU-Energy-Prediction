"""Regenerate the paper's three figures and two table bodies from the aggregate results."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyBboxPatch

from src.config import FIGURES_DIR, RESULTS_DIR, TABLES_DIR

NAMES = {"global_median": "Global median", "family_average": "Family average", "early_power_rule": "Early-power rule",
         "early_power_rule_cal": "Calibrated rule", "ridge": "Ridge", "random_forest": "Random Forest",
         "xgboost": "XGBoost", "mlp": "MLP", "two_step": "Two-step"}
SELECT = ["early_power_rule", "ridge", "random_forest", "xgboost", "two_step"]
W = [10, 30, 60, 180]
A, B, C = "test_a_unseen_jobs", "test_b_unseen_families", "test_c_unseen_models"
INK, GRID, NAVY, BLUE, GREY = "#222222", "#dddddd", "#1f4e79", "#2a78d6", "#6b6b6b"
STYLE = {"font.family": "serif", "font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"], "mathtext.fontset": "stix",
         "font.size": 8, "axes.labelsize": 8.5, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
         "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6, "pdf.fonttype": 42,
         "axes.axisbelow": True, "legend.frameon": False, "axes.grid": False}


def save(fig, name):
    FIGURES_DIR.mkdir(exist_ok=True)
    fig.savefig(FIGURES_DIR / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(FIGURES_DIR / f"{name}.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def latex(name, rows):
    TABLES_DIR.mkdir(exist_ok=True)
    (TABLES_DIR / f"{name}.tex").write_text(" \\\\\n".join(rows) + " \\\\\n\\bottomrule\n")


def tables():
    S = pd.read_csv(RESULTS_DIR / "experiment_1/summary_all_tests.csv").set_index(["scheme", "model"])
    K = pd.read_csv(RESULTS_DIR / "cost_benchmark/model_costs.csv").set_index("model")
    mae, mape = ("MAE_kwh_mean", 2), ("MAPE_pct_mean", 1)
    best = {(t, c): min(round(S.loc[(t, m), c], d) for m in NAMES) for t in (A, B, C) for c, d in (mae, mape)}

    def val(t, m, col):
        x = round(S.loc[(t, m), col[0]], col[1])
        s = f"{x:.{col[1]}f}"
        return f"\\textbf{{{s}}}" if x == best[(t, col[0])] else s

    rows = []
    for m, label in NAMES.items():
        bias = round(S.loc[(A, m), "Bias_pct_mean"], 1)
        k = K.loc[m]
        rows.append(" & ".join([
            label, val(A, m, mae), val(A, m, mape), "0.0" if bias == 0 else f"${bias:+.1f}$",
            val(B, m, mae), val(B, m, mape), val(C, m, mae), val(C, m, mape),
            f"{k['size_KiB']:,.0f}" if k["size_KiB"] > 100 else f"{k['size_KiB']:.2f}",
            "$<$0.001" if k["train_s"] < 0.0005 else f"{k['train_s']:.3f}", f"{k['predict_ms_per_1000_jobs']:.3f}"]))
    latex("paper_generalization", rows)

    M = pd.read_csv(RESULTS_DIR / "experiment_3/fixed_per_seed_metrics.csv")
    G = M[M.comparison == "extended"].groupby(["model", "window_min"]).MAE_kwh.mean()
    P = pd.read_csv(RESULTS_DIR / "experiment_3/pv_mean_seed_metrics.csv")
    P = P[(P.model == "xgboost") & (P.jobs_per_day == 10)].set_index("window_min").within_5pct_mean
    rows = [NAMES[m] + " & " + " & ".join(f"{G[m, w]:.3f}" for w in W) for m in SELECT]
    rows.append("\\midrule PV success (10/day, \\%) & " + " & ".join(f"{P[w]:.2f}" for w in W))
    latex("paper_observation", rows)


def pipeline():
    steps = [("1. Dataset", "3,090 labelled\ntraining jobs"), ("2. Preprocess", "Causal minute-\nlevel data"),
             ("3. Features", "13 inputs from the\nobserved window"), ("4. Predict", "Remaining\nenergy"),
             ("5. Evaluate", "RQ1, RQ2\nand RQ3"), ("6. PV sizing", "30-day fleets,\ntwo sites")]
    fig = plt.figure(figsize=(7.16, 0.82))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 7.16), ylim=(0, 0.82))
    ax.axis("off")
    w = 1.04
    gap = (7.12 - 6 * w) / 5
    for i, (head, text) in enumerate(steps):
        x = 0.02 + i * (w + gap)
        ax.add_patch(FancyBboxPatch((x, 0.03), w, 0.76, boxstyle="round,pad=0,rounding_size=.05", fc="#eaf2fb", ec=NAVY, lw=0.8))
        ax.text(x + w / 2, 0.62, head, ha="center", va="center", weight="bold", fontsize=9, color=INK)
        ax.text(x + w / 2, 0.29, text, ha="center", va="center", fontsize=8, color=INK, linespacing=1.15)
        if i < 5:
            ax.annotate("", (x + w + gap - 0.01, 0.41), (x + w + 0.01, 0.41),
                        arrowprops=dict(arrowstyle="-|>", lw=0.9, color=NAVY, mutation_scale=7, shrinkA=0, shrinkB=0))
    save(fig, "paper_pipeline")


def fleet():
    F = pd.read_csv(RESULTS_DIR / "experiment_1/fleet_all.csv.gz")
    F = F[(F.scheme == A) & (F.source == "seed_mean") & (F.draw_seed == 0) & (F["mix"] == "data mix")
          & (F.scenario == "random") & (F.family == "all")]
    N = [1, 2, 5, 10, 20, 50, 100, 200]
    fig, ax = plt.subplots(figsize=(3.45, 2.0))
    for m, c, k in [("xgboost", BLUE, "o"), ("family_average", "#eb6834", "s"), ("early_power_rule_cal", "#1baf7a", "^"),
                    ("early_power_rule", GREY, "D")]:
        y = F[F.model == m].set_index("jobs_per_day").loc[N, "within_5pct"]
        ax.plot(range(8), y, marker=k, color=c, label=NAMES[m], ms=4.5, lw=1.5)
    ax.axhline(95, color=INK, lw=0.8, ls="--")
    ax.text(-0.25, 97, "95% criterion", va="bottom", fontsize=8, color=INK)
    ax.set_xticks(range(8), N)
    ax.set_ylim(-3, 112)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Jobs per day")
    ax.set_ylabel("Draws within ±5% (%)")
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.legend(ncol=2, loc="lower center", bbox_to_anchor=(0.45, 1.0), handlelength=1.8, labelspacing=0.25, columnspacing=1.4)
    save(fig, "paper_fleet")


def diagnostic():
    D = pd.read_csv(RESULTS_DIR / "experiment_2/scenario_summary.csv").set_index("scenario").MAPE_pct_mean
    v = D.loc[["early_power_rule", "known_later_power", "known_run_time"]].tolist()
    fig, ax = plt.subplots(figsize=(3.45, 1.1))
    ax.barh([2, 1, 0], v, 0.62, color=[GREY, GREY, BLUE])
    for y, x in zip([2, 1, 0], v):
        ax.text(x + 1.5, y, f"{x:.1f}", va="center", fontsize=8.5, color=INK)
    ax.set_yticks([2, 1, 0], ["Early-power rule", "True later power", "True remaining time"])
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 120)
    ax.set_xlabel("MAPE (%)")
    ax.grid(axis="x", color=GRID, lw=0.5)
    save(fig, "paper_diagnostic")


def make():
    with plt.rc_context(STYLE):
        tables()
        pipeline()
        fleet()
        diagnostic()


if __name__ == "__main__":
    make()
