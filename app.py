import json

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Flight Delay Prediction", page_icon="✈️", layout="wide")

AIRLINES = {
    "AA": "American Airlines", "AS": "Alaska Airlines", "B6": "JetBlue", "DL": "Delta Air Lines",
    "EV": "ExpressJet", "F9": "Frontier", "HA": "Hawaiian Airlines", "MQ": "American Eagle (Envoy)",
    "NK": "Spirit Airlines", "OO": "SkyWest", "UA": "United Airlines", "US": "US Airways",
    "VX": "Virgin America", "WN": "Southwest Airlines",
}
DAYS = {1: "Monday", 2: "Tuesday", 3: "Wednesday", 4: "Thursday", 5: "Friday", 6: "Saturday", 7: "Sunday"}
MONTHS = {1: "January", 2: "February", 3: "March", 4: "April", 5: "May", 6: "June", 7: "July",
          8: "August", 9: "September", 10: "October", 11: "November", 12: "December"}


# ---------- load files once ----------
@st.cache_resource
def load_model():
    return joblib.load("flight_delay_model.joblib")


@st.cache_data
def load_files():
    sample = pd.read_csv("app_sample.csv")
    routes = pd.read_csv("routes.csv")
    with open("model_metrics.json") as f:
        metrics = json.load(f)
    return sample, routes, metrics


model = load_model()
sample, routes, metrics = load_files()
THRESHOLD = metrics["threshold"]


def pct_delayed(df, col):
    """% of delayed flights for each value of a column."""
    return (df.groupby(col)["DELAYED"].mean() * 100).round(1).rename("% delayed")


# ---------- header ----------
st.title("✈️ Flight Delay Prediction")
st.caption("CDS-4003 project · CRISP-DM · Will a US domestic flight arrive 15+ minutes late? "
           "Predicted from the flight schedule only.")

tab_pred, tab_insights, tab_model, tab_about = st.tabs(
    ["🔮 Predict a flight", "📊 Delay insights", "📈 Model results", "ℹ️ About the project"])

# ---------- 1) predict ----------
with tab_pred:
    st.subheader("Enter the flight details")
    c1, c2, c3 = st.columns(3)
    with c1:
        airline = st.selectbox("Airline", list(AIRLINES), format_func=lambda c: f"{c} – {AIRLINES[c]}",
                               index=list(AIRLINES).index("AA"))
        origins = sorted(routes["ORIGIN_AIRPORT"].unique())
        origin = st.selectbox("From (origin airport)", origins, index=origins.index("ORD"))
    with c2:
        dests = sorted(routes.loc[routes["ORIGIN_AIRPORT"] == origin, "DESTINATION_AIRPORT"].unique())
        dest = st.selectbox("To (destination airport)", dests, index=dests.index("LAX") if "LAX" in dests else 0)
        month = st.selectbox("Month", list(MONTHS), format_func=MONTHS.get, index=6)
    with c3:
        day = st.selectbox("Day of week", list(DAYS), format_func=DAYS.get, index=4)
        hour = st.slider("Scheduled departure hour", 0, 23, 18, format="%d:00")

    route = routes[(routes["ORIGIN_AIRPORT"] == origin) & (routes["DESTINATION_AIRPORT"] == dest)].iloc[0]
    st.caption(f"Route {origin} → {dest}: {route['DISTANCE']:,.0f} miles, "
               f"usually {route['SCHEDULED_TIME']:.0f} minutes scheduled.")

    if st.button("Predict delay risk", type="primary"):
        flight = pd.DataFrame([{
            "AIRLINE": airline, "ORIGIN_AIRPORT": origin, "DESTINATION_AIRPORT": dest,
            "MONTH": month, "DAY_OF_WEEK": day, "DEP_HOUR": hour,
            "SCHEDULED_TIME": route["SCHEDULED_TIME"], "DISTANCE": route["DISTANCE"],
        }])
        proba = float(model.predict_proba(flight)[0, 1])
        average = sample["DELAYED"].mean()

        m1, m2, m3 = st.columns(3)
        m1.metric("Chance of a 15+ min delay", f"{proba:.0%}")
        m2.metric("Average flight", f"{average:.0%}")
        m3.metric("Decision threshold", f"{THRESHOLD:.0%}")
        st.progress(min(proba, 1.0))

        if proba >= THRESHOLD:
            st.error("**HIGH RISK — prepare.** Put standby crew on alert and warn passengers with tight connections.")
        else:
            st.success("**Low risk — no action needed.** Normal operations.")
        st.caption("The threshold was chosen to give the lowest cost of mistakes "
                   f"(missed delay = AED {metrics['cost_fn']:,}, false alarm = AED {metrics['cost_fp']:,}).")

# ---------- 2) insights ----------
with tab_insights:
    st.write(f"Based on a sample of {len(sample):,} cleaned 2015 flights.")
    k1, k2, k3 = st.columns(3)
    k1.metric("Flights delayed 15+ min", f"{sample['DELAYED'].mean():.1%}")
    busy_hours = sample["DEP_HOUR"].value_counts()
    busy_hours = sample[sample["DEP_HOUR"].isin(busy_hours[busy_hours >= 300].index)]
    k2.metric("Worst departure hour", f"{pct_delayed(busy_hours, 'DEP_HOUR').idxmax()}:00")
    k3.metric("Most punctual airline", AIRLINES[pct_delayed(sample, "AIRLINE").idxmin()])

    c1, c2 = st.columns(2)
    c1.markdown("**% delayed by departure hour**")
    c1.line_chart(pct_delayed(sample, "DEP_HOUR"))
    c2.markdown("**% delayed by month** (October was removed in cleaning)")
    c2.bar_chart(pct_delayed(sample, "MONTH").rename(index=lambda m: f"{m:02d} {MONTHS[m][:3]}"))

    c3, c4 = st.columns(2)
    c3.markdown("**% delayed by airline**")
    c3.bar_chart(pct_delayed(sample, "AIRLINE").sort_values(ascending=False))
    c4.markdown("**% delayed by day of week**")
    c4.bar_chart(pct_delayed(sample, "DAY_OF_WEEK").rename(index=lambda d: f"{d} {DAYS[d][:3]}"))

    st.markdown("**Busiest 15 origin airports**")
    top = sample["ORIGIN_AIRPORT"].value_counts().head(15).index
    busy = sample[sample["ORIGIN_AIRPORT"].isin(top)]
    st.bar_chart(pct_delayed(busy, "ORIGIN_AIRPORT").sort_values(ascending=False))

# ---------- 3) model results ----------
with tab_model:
    final = metrics["final"]
    st.subheader(f"Final model: Random Forest (threshold {THRESHOLD})")
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Recall (delays caught)", f"{final['Recall']:.1%}")
    m2.metric("Precision", f"{final['Precision']:.1%}")
    m3.metric("ROC AUC", f"{final['ROC AUC']:.3f}")
    m4.metric("F1", f"{final['F1']:.3f}")
    m5.metric("Accuracy", f"{final['Accuracy']:.1%}")

    st.markdown("**Model comparison on the test set (threshold 0.5)**")
    st.dataframe(pd.DataFrame(metrics["comparison"]).set_index("Model").round(3))

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Confusion matrix (test set)**")
        cm = metrics["confusion_matrix"]
        st.dataframe(pd.DataFrame(cm, index=["Actual: on time", "Actual: delayed"],
                                  columns=["Predicted: on time", "Predicted: delayed"]))
        st.markdown("**Cost of mistakes (test set)**")
        st.dataframe(pd.DataFrame(metrics["strategies"]).set_index("Strategy"))
    with c2:
        st.markdown("**ROC curve**")
        roc = pd.DataFrame({"Random Forest": metrics["roc"]["tpr"],
                            "Random guess": metrics["roc"]["fpr"]}, index=metrics["roc"]["fpr"])
        roc.index.name = "False positive rate"
        st.line_chart(roc)

    c3, c4 = st.columns(2)
    with c3:
        st.markdown("**Lift: riskiest flights first (10 groups of 10%)**")
        lift = pd.DataFrame(metrics["lift"]).set_index("decile")
        st.dataframe(lift[["% delayed", "cumulative % of all delays", "lift"]])
    with c4:
        st.markdown("**Top features**")
        imp = pd.Series(metrics["importance"]).rename("importance")
        imp.index = imp.index.str.replace("_infrequent_sklearn", "_other")
        st.bar_chart(imp)

    cv = metrics["cv_auc"]
    st.caption(f"5-fold cross-validation AUC: {sum(cv) / len(cv):.3f} (from {min(cv):.3f} to {max(cv):.3f}), "
               f"so the model is stable. Train rows: {metrics['train_rows']:,}, test rows: {metrics['test_rows']:,}.")

# ---------- 4) about ----------
with tab_about:
    st.markdown("""
**Business problem.** About 1 in 5 flights arrives late. If the operations team knows the day before which
flights are risky, it can prepare standby crew and protect passengers' connections.

**Data.** `make_dataset.py` takes 300,000 real 2015 US flights (US DOT, Kaggle) and adds quality problems on
purpose: missing values, messy airline names, distances stored as text, impossible values, mixed date formats
and 6,000 duplicate rows. The result has 306,000 rows and 32 columns.

**Preparation.** Removed duplicates, cancelled/diverted flights and October rows with numeric airport IDs.
Cleaned airline labels and data types, filled missing values (route medians, day from date), and used only
information known before departure. Categories are one-hot encoded first, then all columns are scaled.

**Modeling.** Logistic Regression, Decision Tree and Random Forest with balanced class weights,
5-fold cross-validation and a GridSearchCV tuning step. Random Forest won.

**Evaluation.** The threshold was chosen by cost. The model catches about 3 in 4 delays and is cheaper
than both "do nothing" and "prepare for every flight".

**Limits.** No weather or air-traffic data, so the model ranks risk but cannot predict exactly. Data is from 2015.
""")
    rows = pd.Series(metrics["rows"], name="Rows").to_frame()
    st.markdown("**Rows after each cleaning step**")
    st.dataframe(rows)
