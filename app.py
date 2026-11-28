"""Streamlit UI.  Run: streamlit run app.py"""
import json
from pathlib import Path

import pandas as pd
import streamlit as st

from src.features import clean
from src.scoring import score_batch, score_one, to_safe_csv

ROOT = Path(__file__).parent
COLORS = {"Hot": "red", "Warm": "orange", "Cold": "blue"}
st.set_page_config(page_title="Smart Lead Scoring", page_icon="🎯", layout="wide")


@st.cache_data
def history():
    return pd.read_csv(ROOT / "data" / "Leads.csv")


@st.cache_data
def cached_batch(df):
    return score_batch(df)


def options(column):
    values = clean(history())[column].dropna().value_counts().index.tolist()
    return ["(not provided)"] + values


def select(container, label, column, default):
    opts = options(column)
    return container.selectbox(label, opts, index=opts.index(default) if default in opts else 0,
                               format_func=str.title)


st.title("🎯 Smart Lead Scoring & Conversion Predictor")
simulator, queue, analytics = st.tabs(["Single Lead Simulator", "Batch Upload & Sales Queue",
                                       "Business Analytics"])

with simulator:
    with st.form("lead"):
        a, b, c = st.columns(3)
        lead = {
            "TotalVisits": a.number_input("Total visits", 0, 500, 4),
            "Total Time Spent on Website": a.number_input("Time on website (seconds)", 0, 10000, 900),
            "Page Views Per Visit": a.number_input("Page views per visit", 0.0, 100.0, 3.0),
            "Do Not Email": select(a, "Do not email", "Do Not Email", "no"),
            "Lead Origin": select(b, "Lead origin", "Lead Origin", "landing page submission"),
            "Lead Source": select(b, "Lead source", "Lead Source", "google"),
            "Last Activity": select(b, "Last activity", "Last Activity", "sms sent"),
            "A free copy of Mastering The Interview": select(
                b, "Requested free guide", "A free copy of Mastering The Interview", "no"),
            "What is your current occupation": select(
                c, "Occupation", "What is your current occupation", "working professional"),
            "Specialization": select(c, "Specialization", "Specialization", "finance management"),
            "City": select(c, "City", "City", "mumbai"),
            "Country": select(c, "Country", "Country", "india"),
        }
        submitted = st.form_submit_button("Score lead", type="primary")
    if submitted:
        result = score_one({k: v for k, v in lead.items() if v != "(not provided)"})
        tier = result["tier"]
        left, right = st.columns([1, 2])
        left.metric("Conversion probability", f"{result['conversion_probability']:.1%}")
        left.markdown(f"## :{COLORS[tier]}-background[{tier} Lead]")
        right.subheader("Top 3 reasons (SHAP)")
        for r in result["top_reasons"]:
            icon = "🔼" if r["effect"] == "raises" else "🔽"
            right.markdown(f"{icon} **{r['reason']}** ({r['effect']} the score)")
        st.info(f"**Next best action:** {result['next_best_action']}")

with queue:
    st.write("Upload raw leads as CSV. They are ranked from highest to lowest probability.")
    sample = ROOT / "data" / "sample_leads.csv"
    st.download_button("Download sample CSV", sample.read_bytes(), "sample_leads.csv", "text/csv")
    upload = st.file_uploader("Lead CSV", type="csv")
    if upload is not None:
        try:
            ranked = cached_batch(pd.read_csv(upload))
        except (ValueError, UnicodeDecodeError) as exc:
            st.error(f"Could not score this file: {exc}")
        else:
            counts = ranked["Tier"].value_counts()
            for col, tier in zip(st.columns(3), COLORS):
                col.metric(f"{tier} leads", int(counts.get(tier, 0)))
            chosen = st.multiselect("Filter by tier", list(COLORS), default=list(COLORS))
            view = ranked[ranked["Tier"].isin(chosen)]
            st.dataframe(view, hide_index=True)
            st.download_button("Export prioritized call list", to_safe_csv(view),
                               "prioritized_call_list.csv", "text/csv", type="primary")

with analytics:
    df = history()
    data = clean(df).assign(Converted=df["Converted"])
    summary = json.loads((ROOT / "reports" / "summary.json").read_text())
    a, b, c = st.columns(3)
    a.metric("Historical leads", f"{len(df):,}")
    b.metric("Conversion rate", f"{df['Converted'].mean():.1%}")
    c.metric("Production model", summary["best_model"])

    st.subheader("Conversion funnel")
    web = data["TotalVisits"].fillna(0) > 0
    engaged = web & (data["Total Time Spent on Website"] >= 300)
    stages = {"1. All leads": len(df), "2. Visited website": int(web.sum()),
              "3. Spent 5+ minutes": int(engaged.sum()),
              "4. Engaged and converted": int((engaged & (data["Converted"] == 1)).sum())}
    st.dataframe(pd.DataFrame({"Stage": list(stages), "Leads": list(stages.values())}),
                 hide_index=True, column_config={"Leads": st.column_config.ProgressColumn(
                     "Leads", format="%d", min_value=0, max_value=len(df))})

    st.subheader("Lead source performance")
    perf = (data.groupby("Lead Source")["Converted"].agg(Leads="count", Rate="mean")
            .query("Leads >= 30").sort_values("Rate", ascending=False))
    left, right = st.columns(2)
    left.caption("Conversion rate (sources with 30+ leads)")
    left.bar_chart(perf["Rate"], horizontal=True)
    right.caption("Lead volume")
    right.bar_chart(perf["Leads"], horizontal=True)

    st.subheader("Model evaluation (held-out test set)")
    st.dataframe(pd.read_csv(ROOT / "reports" / "model_comparison.csv").round(3), hide_index=True)
    st.caption("Actual conversion by predicted tier")
    st.dataframe(pd.read_csv(ROOT / "reports" / "tier_performance.csv")
                 .rename(columns={"count": "Leads", "sum": "Converted", "mean": "Conversion rate"})
                 .round(3), hide_index=True)
    for col, name in zip(st.columns(3), ["roc_curve", "pr_curve", "confusion_matrix"]):
        col.image(str(ROOT / "reports" / f"{name}.png"))
