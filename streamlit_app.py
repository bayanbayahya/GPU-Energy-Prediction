"""Streamlit page that shows the saved aggregate results. It trains nothing and needs no licensed data.

The summary numbers are stored at the end of the settings below, copied from the results folder of the repository,
so this file runs from any folder:  streamlit run streamlit_app.py
"""
from io import StringIO

import altair as alt
import pandas as pd
import streamlit as st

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


SUN_HOURS = {"jeddah": 5.927096, "holyoke": 3.840822}  # mean peak sun hours a day, 2021
DATA = {
    "experiment_1/summary_all_tests.csv": """scheme,model,MAE_kwh_mean,MAPE_pct_mean,Bias_pct_mean
test_a_unseen_jobs,early_power_rule,1.17796699428,98.999462816,-18.9012442716
test_a_unseen_jobs,early_power_rule_cal,1.29902683056,125.207472351,0.850641533576
test_a_unseen_jobs,family_average,1.25398786268,240.003329811,0.000238912499195
test_a_unseen_jobs,global_median,1.18246747049,179.79814783,-38.3062345117
test_a_unseen_jobs,mlp,0.875281345587,82.9698760571,-1.49530929675
test_a_unseen_jobs,mlp_uncal,0.836011859332,65.0890561236,-20.0222686505
test_a_unseen_jobs,random_forest,0.867921208142,83.0700682769,1.38884386694
test_a_unseen_jobs,random_forest_uncal,0.821970032065,60.9543796518,-21.1118551689
test_a_unseen_jobs,ridge,1.04462267336,112.57216234,-0.162301678754
test_a_unseen_jobs,ridge_uncal,0.961361314899,81.4108063861,-24.7317885089
test_a_unseen_jobs,two_step,0.880847673449,79.391689691,-0.186008438286
test_a_unseen_jobs,xgboost,0.871641226997,81.3630946763,0.536905229174
test_a_unseen_jobs,xgboost_uncal,0.829447213138,62.2434767474,-19.4816556484
test_b_unseen_families,early_power_rule,1.38248607859,115.48329803,-16.9831564546
test_b_unseen_families,early_power_rule_cal,1.53056020755,127.846459067,-0.789728036671
test_b_unseen_families,family_average,1.30586435299,296.949772689,-2.77507936191
test_b_unseen_families,global_median,1.21278309461,187.116798451,-39.7685631108
test_b_unseen_families,mlp,1.16536885815,138.225597521,-14.6713858489
test_b_unseen_families,mlp_uncal,1.11558517244,112.740154676,-29.9108248474
test_b_unseen_families,random_forest,1.13154647225,155.434283782,-16.764248091
test_b_unseen_families,random_forest_uncal,1.09862058698,124.224009967,-33.4854767396
test_b_unseen_families,ridge,1.26514410393,140.705898732,1.59548513568
test_b_unseen_families,ridge_uncal,1.11900983728,107.342852023,-22.0726843944
test_b_unseen_families,two_step,1.34365972506,137.670043222,2.76694006455
test_b_unseen_families,xgboost,1.12274819048,143.096990972,-17.6192679239
test_b_unseen_families,xgboost_uncal,1.09227871539,115.591473171,-33.0811602507
test_c_unseen_models,early_power_rule,1.44742271282,121.64545082,-8.74332282544
test_c_unseen_models,early_power_rule_cal,1.6834621671,156.455148026,18.3050738374
test_c_unseen_models,family_average,1.38973111989,328.876371712,3.96601608353
test_c_unseen_models,global_median,1.20274613957,184.479321445,-39.5963457778
test_c_unseen_models,mlp,1.01501858318,118.235525501,-1.75756515628
test_c_unseen_models,mlp_uncal,0.954512195043,92.1504958701,-20.4287118131
test_c_unseen_models,random_forest,1.02236152932,129.629064101,-4.30260132028
test_c_unseen_models,random_forest_uncal,0.969224488578,98.0969474285,-24.7208369394
test_c_unseen_models,ridge,1.26181627131,196.809046321,12.2275242268
test_c_unseen_models,ridge_uncal,1.10465678293,143.243658898,-15.2487406983
test_c_unseen_models,two_step,1.20402223246,105.475508087,12.6989592866
test_c_unseen_models,xgboost,1.00550306843,112.041402836,-6.43670997673
test_c_unseen_models,xgboost_uncal,0.960084751174,87.274046138,-24.6053974136
""",
    "experiment_2/scenario_summary.csv": """scenario,MAPE_pct_mean
early_power_rule,98.999462816
known_later_power,102.216522373
known_run_time,4.14083827676
""",
    "experiment_3/fixed_seed_mean_metrics.csv": """window_min,comparison,model,MAE_seed_metric_mean
10,extended,early_power_rule,1.18120450931
10,extended,early_power_rule_cal,1.3003789748
10,extended,family_average,1.36475902165
10,extended,global_median,1.35766008565
10,extended,ridge,1.19581907858
10,extended,random_forest,1.1106604076
10,extended,xgboost,1.0936449486
10,extended,mlp,1.13303074865
10,extended,two_step,1.12052395516
30,extended,early_power_rule,1.18185730073
30,extended,early_power_rule_cal,1.29509244979
30,extended,family_average,1.34265668574
30,extended,global_median,1.32827741861
30,extended,ridge,1.19467965957
30,extended,random_forest,1.09713613481
30,extended,xgboost,1.07982074031
30,extended,mlp,1.12891029568
30,extended,two_step,1.097104564
60,extended,early_power_rule,1.18071777112
60,extended,early_power_rule_cal,1.29115884951
60,extended,family_average,1.31289507868
60,extended,global_median,1.2897895534
60,extended,ridge,1.19321594509
60,extended,random_forest,1.09571225191
60,extended,xgboost,1.08031240106
60,extended,mlp,1.12689066739
60,extended,two_step,1.08864848364
180,extended,early_power_rule,1.18003157901
180,extended,early_power_rule_cal,1.28793853781
180,extended,family_average,1.23233593393
180,extended,global_median,1.18170791514
180,extended,ridge,1.17761848337
180,extended,random_forest,1.09751200264
180,extended,xgboost,1.08258298061
180,extended,mlp,1.15004819194
180,extended,two_step,1.08376056134
""",
    "experiment_1/fleet_all.csv.gz": """scheme,jobs_per_day,model,within_5pct
test_a_unseen_jobs,1,family_average,18
test_a_unseen_jobs,1,early_power_rule,11
test_a_unseen_jobs,1,early_power_rule_cal,19
test_a_unseen_jobs,1,xgboost,24
test_a_unseen_jobs,2,family_average,18
test_a_unseen_jobs,2,early_power_rule,10
test_a_unseen_jobs,2,early_power_rule_cal,24
test_a_unseen_jobs,2,xgboost,36
test_a_unseen_jobs,5,family_average,40
test_a_unseen_jobs,5,early_power_rule,7
test_a_unseen_jobs,5,early_power_rule_cal,26
test_a_unseen_jobs,5,xgboost,55
test_a_unseen_jobs,10,family_average,53
test_a_unseen_jobs,10,early_power_rule,6
test_a_unseen_jobs,10,early_power_rule_cal,46
test_a_unseen_jobs,10,xgboost,75
test_a_unseen_jobs,20,family_average,69
test_a_unseen_jobs,20,early_power_rule,2
test_a_unseen_jobs,20,early_power_rule_cal,54
test_a_unseen_jobs,20,xgboost,80
test_a_unseen_jobs,50,family_average,87
test_a_unseen_jobs,50,early_power_rule,0
test_a_unseen_jobs,50,early_power_rule_cal,73
test_a_unseen_jobs,50,xgboost,99
test_a_unseen_jobs,100,family_average,98
test_a_unseen_jobs,100,early_power_rule,0
test_a_unseen_jobs,100,early_power_rule_cal,92
test_a_unseen_jobs,100,xgboost,100
test_a_unseen_jobs,200,family_average,100
test_a_unseen_jobs,200,early_power_rule,0
test_a_unseen_jobs,200,early_power_rule_cal,100
test_a_unseen_jobs,200,xgboost,100
test_b_unseen_families,1,family_average,19
test_b_unseen_families,1,early_power_rule,1
test_b_unseen_families,1,early_power_rule_cal,3
test_b_unseen_families,1,xgboost,11
test_b_unseen_families,2,family_average,24
test_b_unseen_families,2,early_power_rule,1
test_b_unseen_families,2,early_power_rule_cal,5
test_b_unseen_families,2,xgboost,16
test_b_unseen_families,5,family_average,37
test_b_unseen_families,5,early_power_rule,17
test_b_unseen_families,5,early_power_rule_cal,6
test_b_unseen_families,5,xgboost,8
test_b_unseen_families,10,family_average,47
test_b_unseen_families,10,early_power_rule,12
test_b_unseen_families,10,early_power_rule_cal,20
test_b_unseen_families,10,xgboost,1
test_b_unseen_families,20,family_average,61
test_b_unseen_families,20,early_power_rule,7
test_b_unseen_families,20,early_power_rule_cal,27
test_b_unseen_families,20,xgboost,0
test_b_unseen_families,50,family_average,78
test_b_unseen_families,50,early_power_rule,7
test_b_unseen_families,50,early_power_rule_cal,39
test_b_unseen_families,50,xgboost,0
test_b_unseen_families,100,family_average,88
test_b_unseen_families,100,early_power_rule,2
test_b_unseen_families,100,early_power_rule_cal,58
test_b_unseen_families,100,xgboost,0
test_b_unseen_families,200,family_average,89
test_b_unseen_families,200,early_power_rule,0
test_b_unseen_families,200,early_power_rule_cal,64
test_b_unseen_families,200,xgboost,0
test_c_unseen_models,1,family_average,23
test_c_unseen_models,1,early_power_rule,2
test_c_unseen_models,1,early_power_rule_cal,14
test_c_unseen_models,1,xgboost,15
test_c_unseen_models,2,family_average,19
test_c_unseen_models,2,early_power_rule,2
test_c_unseen_models,2,early_power_rule_cal,24
test_c_unseen_models,2,xgboost,26
test_c_unseen_models,5,family_average,34
test_c_unseen_models,5,early_power_rule,13
test_c_unseen_models,5,early_power_rule_cal,12
test_c_unseen_models,5,xgboost,36
test_c_unseen_models,10,family_average,40
test_c_unseen_models,10,early_power_rule,22
test_c_unseen_models,10,early_power_rule_cal,14
test_c_unseen_models,10,xgboost,42
test_c_unseen_models,20,family_average,53
test_c_unseen_models,20,early_power_rule,22
test_c_unseen_models,20,early_power_rule_cal,14
test_c_unseen_models,20,xgboost,30
test_c_unseen_models,50,family_average,62
test_c_unseen_models,50,early_power_rule,28
test_c_unseen_models,50,early_power_rule_cal,6
test_c_unseen_models,50,xgboost,37
test_c_unseen_models,100,family_average,78
test_c_unseen_models,100,early_power_rule,23
test_c_unseen_models,100,early_power_rule_cal,4
test_c_unseen_models,100,xgboost,21
test_c_unseen_models,200,family_average,79
test_c_unseen_models,200,early_power_rule,25
test_c_unseen_models,200,early_power_rule_cal,0
test_c_unseen_models,200,xgboost,19
""",
}

st.set_page_config(page_title="GPU Energy Prediction for Solar Planning", layout="wide")


@st.cache_data
def load(path):
    return pd.read_csv(StringIO(DATA[path]))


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
    d = d[d.model.isin(["early_power_rule", "ridge", "random_forest", "xgboost", "mlp", "two_step"])].copy()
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
    d = d[d.scheme == TESTS[test2]].copy()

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
    psh = SUN_HOURS[place.lower()]
    st.metric("Solar array size", f"{energy * pue / (psh * pr):,.1f} kWp")
    st.caption(f"Size = daily energy × PUE ÷ (peak sun hours × performance ratio). {place} averaged {psh:.2f} peak sun hours "
               "a day in 2021. This matches average daily energy only: it includes no battery, night-time or seasonal design.")

st.divider()
st.caption("Based on aggregate results from the MIT SuperCloud dataset. No job-level data is shown.")
