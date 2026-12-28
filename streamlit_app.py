"""Streamlit page that shows the saved aggregate results. It trains nothing and needs no licensed data.

Run from the repository root:  streamlit run app/streamlit_app.py
"""
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
NAMES = {"global_median": "Global median", "family_average": "Family average", "early_power_rule": "Early-power rule",
         "early_power_rule_cal": "Calibrated rule", "ridge": "Ridge", "random_forest": "Random Forest",
         "xgboost": "XGBoost", "mlp": "MLP", "two_step": "Two-step"}
TESTS = {"New jobs, known workload types (Test A)": "test_a_unseen_jobs",
         "New model variants (Test C)": "test_c_unseen_models",
         "New model families (Test B)": "test_b_unseen_families"}
BLUE = "#2a78d6"
COLORS = {"XGBoost": BLUE, "Family average": "#eb6834", "Calibrated rule": "#1baf7a", "Early-power rule": "#77756f",
          "Two-step": "#4a3aa7", "Random Forest": "#e87ba4", "Ridge": "#eda100", "MLP": "#008300"}


def method_color(names):
    names = sorted(names)
    return alt.Color("Method:N", title=None, scale=alt.Scale(domain=names, range=[COLORS[n] for n in names]))


st.set_page_config(page_title="GPU Energy Prediction for Solar Planning", layout="wide")


@st.cache_data
def load(path):
    return pd.read_csv(RES / path)


@st.cache_data
def sun_hours(place):
    d = pd.read_csv(ROOT / f"data/solar/irradiance_2021_hourly_{place}.csv", parse_dates=["time"])
    return float((d.groupby(d["time"].dt.date)["ghi_wm2"].sum() / 1000).mean())


def table(df, digits=2):
    st.dataframe(df.round(digits), hide_index=True, width="stretch")


st.title("GPU Energy Prediction for Solar Energy Planning in AI Data Centers")
st.write("Can the first ten minutes of a GPU job tell us how much energy the whole job will use, "
         "and is that good enough to size a solar system? This page shows the saved results of the study.")
overview, models, why, watch, solar, calc = st.tabs(
    ["Overview", "Compare methods", "Why it is hard", "Watching longer", "Solar sizing", "Solar calculator"])

summary = load("experiment_1/summary_all_tests.csv")

with overview:
    a = summary[summary.scheme == "test_a_unseen_jobs"].set_index("model")
    c1, c2, c3 = st.columns(3)
    c1.metric("Jobs studied", "3,090", help="22 model variants from 6 families, MIT SuperCloud dataset")
    c2.metric("XGBoost average error", f"{a.MAE_kwh_mean['xgboost']:.2f} kWh", help="Mean absolute error per job, Test A")
    c3.metric("Early-power rule average error", f"{a.MAE_kwh_mean['early_power_rule']:.2f} kWh")
    st.markdown(
        "- **Single jobs are hard to predict.** The main reason is that nobody knows how long a job will run.\n"
        "- **Many jobs together are easier.** For familiar workloads, errors largely cancel over many jobs.\n"
        "- **New workload types need care.** Errors grow when the model has not seen that type before.")
    st.info("The study sizes solar panels for the average daily energy of a group of jobs. It does not forecast a whole "
            "data center, and it does not show that solar power can run one continuously.")

with models:
    test = st.selectbox("What is new to the model?", list(TESTS))
    metric = st.radio("Error measure", ["MAE (kWh)", "MAPE (%)"], horizontal=True)
    col = "MAE_kwh_mean" if metric.startswith("MAE") else "MAPE_pct_mean"
    d = summary[summary.scheme == TESTS[test]].copy()
    d["Method"] = d.model.map(NAMES)
    d = d.dropna(subset=["Method"])
    st.altair_chart(alt.Chart(d).mark_bar(color=BLUE).encode(
        x=alt.X(f"{col}:Q", title=f"{metric}, lower is better"), y=alt.Y("Method:N", sort="x", title=None),
        tooltip=["Method", alt.Tooltip(f"{col}:Q", title=metric, format=".2f")]).properties(height=320), width="stretch")
    table(d[["Method", "MAE_kwh_mean", "MAPE_pct_mean", "Bias_pct_mean"]].rename(columns={
        "MAE_kwh_mean": "MAE (kWh)", "MAPE_pct_mean": "MAPE (%)", "Bias_pct_mean": "Bias (%)"}))
    st.caption("MAPE is large partly because many jobs are small: a small miss in kWh is then a large percentage.")

with why:
    st.write("We gave the early-power rule one fact it could never know in practice, to see which one matters.")
    d = load("experiment_2/scenario_summary.csv")
    order = ["Early-power rule", "Told the later power", "Told the run time"]
    d["Case"] = d.scenario.map(dict(zip(["early_power_rule", "known_later_power", "known_run_time"], order)))
    st.altair_chart(alt.Chart(d).mark_bar(color=BLUE).encode(
        x=alt.X("MAPE_pct_mean:Q", title="MAPE (%), lower is better"), y=alt.Y("Case:N", sort=order, title=None, axis=alt.Axis(labelLimit=200)),
        tooltip=["Case", alt.Tooltip("MAPE_pct_mean:Q", title="MAPE (%)", format=".1f")]).properties(height=170),
        width="stretch")
    st.write("Knowing the run time removes almost all of the error. Knowing the later power does not help.")

with watch:
    st.write("Does it help to watch a job for longer than ten minutes? The same 1,485 jobs are used for every time.")
    d = load("experiment_3/fixed_seed_mean_metrics.csv")
    d = d[(d.comparison == "extended") & d.model.isin(["early_power_rule", "ridge", "random_forest", "xgboost", "mlp", "two_step"])].copy()
    d["Method"] = d.model.map(NAMES)
    pick = st.multiselect("Methods", sorted(d.Method.unique()), default=["Early-power rule", "Two-step", "XGBoost"])
    if pick:
        st.altair_chart(alt.Chart(d[d.Method.isin(pick)]).mark_line(point=True).encode(
            x=alt.X("window_min:O", title="Minutes observed", axis=alt.Axis(labelAngle=0)),
            y=alt.Y("MAE_seed_metric_mean:Q", title="MAE (kWh)", scale=alt.Scale(zero=False)), color=method_color(pick),
            tooltip=["Method", "window_min", alt.Tooltip("MAE_seed_metric_mean:Q", title="MAE (kWh)", format=".3f")]).properties(height=340),
            width="stretch")
        table(d[d.Method.isin(pick)].pivot(index="Method", columns="window_min", values="MAE_seed_metric_mean")
              .rename(columns=lambda c: f"{c} min").reset_index(), 3)
    st.caption("The vertical axis does not start at zero. XGBoost shows no significant gain from watching longer; "
               "the two-step model gains about 2% at 30 and 60 minutes.")

with solar:
    st.write("How often is the predicted solar system within 5% of the size it should be?")
    d = load("experiment_1/fleet_all.csv.gz")
    test2 = st.selectbox("Workloads", [t for t in TESTS if TESTS[t] in set(d.scheme)], key="solar_test")
    d = d[(d.scheme == TESTS[test2]) & (d.source == "seed_mean") & (d.draw_seed == 0) & (d["mix"] == "data mix")
          & (d.scenario == "random") & (d.family == "all")
          & d.model.isin(["xgboost", "family_average", "early_power_rule_cal", "early_power_rule"])].copy()
    d["Method"] = d.model.map(NAMES)
    line = alt.Chart(d).mark_line(point=True).encode(
        x=alt.X("jobs_per_day:O", title="Jobs per day", axis=alt.Axis(labelAngle=0)),
        y=alt.Y("within_5pct:Q", title="Simulations within 5% (%)", scale=alt.Scale(domain=[0, 100])),
        color=method_color(d.Method.unique()),
        tooltip=["Method", "jobs_per_day", alt.Tooltip("within_5pct:Q", title="Within 5% (%)", format=".0f")])
    rule = alt.Chart(pd.DataFrame({"y": [95]})).mark_rule(strokeDash=[5, 4]).encode(y="y:Q")
    st.altair_chart((line + rule).properties(height=360), width="stretch")
    st.caption("The dashed line is the 95% target set in the study.")

with calc:
    st.write("Turn a daily energy figure into a solar array size, using the formula of the paper.")
    c1, c2 = st.columns(2)
    place = c1.selectbox("Location", ["Jeddah", "Holyoke"])
    energy = c1.number_input("GPU energy per day (kWh)", min_value=0.0, value=100.0, step=10.0)
    pue = c2.number_input("PUE (facility overhead)", min_value=1.0, max_value=3.0, value=1.4, step=0.05)
    pr = c2.number_input("Performance ratio of the panels", min_value=0.3, max_value=1.0, value=0.8, step=0.05)
    psh = sun_hours(place.lower())
    st.metric("Solar array size", f"{energy * pue / (psh * pr):,.1f} kWp")
    st.caption(f"Size = daily energy × PUE ÷ (peak sun hours × performance ratio). {place} averaged {psh:.2f} peak sun hours "
               "a day in 2021. This matches average daily energy only: it includes no battery, night-time or seasonal design.")

st.divider()
st.caption("Based on aggregate results from the MIT SuperCloud dataset. No job-level data is shown.")
