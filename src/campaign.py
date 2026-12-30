import json
import pandas as pd
import streamlit as st
from .impact import impact, profile, compare
from .predict import ROOT
from .retention import LABELS


def campaign(rows):
    st.subheader("Campaign economics")
    st.caption(f"Planning for {len(rows):,} shortlisted accounts. Use the same currency as the monthly bills.")
    a, b, c, d = st.columns(4)
    success = a.slider("Churn prevented (%)", 0, 100, 20, key="prevented") / 100
    months = b.slider("Extra months retained", 1, 24, 3)
    margin = c.slider("Contribution margin (%)", 0, 100, 60) / 100
    cost = d.number_input("Cost per contact", 0., 100000., 10., step=1.)
    out = impact(rows, success, months, margin, cost)
    a, b, c, d = st.columns(4)
    a.metric("Expected saves", f"{out['saved']:,.2f}", border=True)
    b.metric("Campaign cost", f"{out['spend']:,.2f}", border=True)
    c.metric("Net contribution", f"{out['net']:,.2f}", border=True)
    d.metric("Return on spend", f"{out['roi']:.1%}" if out["roi"] is not None else "N/A", border=True)
    threshold = out["break_even"]
    if threshold is None:
        st.info("No contribution available under these assumptions.")
    elif threshold > 1:
        st.warning("Even preventing all expected churn would leave a loss at this cost.")
    else:
        st.write(f"Break-even requires preventing **{threshold:.1%}** of expected churn. "
                 f"Projected retained revenue is **{out['revenue']:,.2f}**.")
    rates = range(0, 101, 5)
    curve = pd.DataFrame({"Churn prevented (%)": list(rates),
                          "Net contribution": [impact(rows, rate / 100, months, margin, cost)["net"]
                                               for rate in rates]})
    st.line_chart(curve, x="Churn prevented (%)", y="Net contribution", color="#0d9488", height=220)
    st.caption("Scenario only. Each account's score weights its monthly bill. Multiply by prevention rate, "
               "extra months and margin, then subtract contact costs. The model does not measure offer effectiveness.")


def monitor(batch):
    baseline = json.loads((ROOT / "reports/reference.json").read_text())
    current = profile(batch)
    distances = compare(current, baseline)
    st.subheader("Batch health")
    st.caption("Compares the whole batch with the training population, before outreach filters.")
    a, b, c = st.columns(3)
    a.metric("Batch size", f"{len(batch):,}", border=True)
    b.metric("Mean score", f"{current['mean_score']:.1%}", border=True)
    c.metric("Training mean", f"{baseline['mean_score']:.1%}", border=True)
    if len(batch) < 100:
        st.info("Fewer than 100 accounts. The comparison is descriptive only. Drift alerts are paused.")
    else:
        cutoff = st.slider("Flag distance at or above (%)", 5, 50, 15, step=5) / 100
        flags = distances.loc[distances.Distance >= cutoff, "Field"].tolist()
        if flags:
            st.warning("Review distribution changes in " + ", ".join(LABELS.get(f, "Model score") for f in flags))
        else:
            st.success("No fields reached the selected distance.")
    distances["Field"] = distances.Field.map(lambda f: LABELS.get(f, "Model score"))
    distances["Distance"] *= 100
    report = distances.rename(columns={"Distance": "Distance (%)"}).round(2)
    st.dataframe(report, hide_index=True)
    st.caption(f"Total variation distance compares category or bin shares with {baseline['count']:,} "
               "training accounts. 0% means identical shares and 100% means no overlap. "
               "The final columns describe the most changed bin. Drift alone cannot establish accuracy loss.")
    st.download_button("Export drift report", report.to_csv(index=False), "drift.csv", "text/csv")
