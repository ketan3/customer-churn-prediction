import csv
import json
from api.batch import rank_csv
from src.segments import REPORT
from src.campaign import campaign, monitor
from src.what_if import render
from src.assistant_ui import assistant
import streamlit as st
import pandas as pd
from api.main import Customer, explain_customer
from src.retention import LABELS
from src.predict import ROOT, read_model

st.set_page_config(page_title="Retention desk", page_icon=":material/insights:", layout="wide")
st.markdown("""
<style>
[data-testid="stMainBlockContainer"] {max-width:1400px;padding-top:3.75rem}
.desk-banner {background:linear-gradient(115deg,#102e40,#075a59);border-radius:18px;
 color:#f4fffc;padding:24px 30px;margin-bottom:8px}
.desk-banner small {color:#88edce;letter-spacing:2px;font-weight:650}
.desk-banner h1 {color:white;font-size:2.1rem;padding:6px 0}
.desk-banner p {margin:0;color:#dbf4ee}
[data-testid="stMetric"] {font-variant-numeric:tabular-nums}
</style>
<header class="desk-banner"><small>TELCO &nbsp; / &nbsp; CUSTOMER ANALYTICS</small>
<h1>Retention desk</h1><p>Review risk, compare plans and estimate the value of outreach.</p></header>
""", unsafe_allow_html=True)
review, simulator, queue, insights, performance, advisor = st.tabs(
    ["Customer review", "What-if simulator", "Batch & ROI", "Churn trends", "Model performance", "Retention tools"])
levels = read_model()["categories"]
with review:
    st.subheader("Account details")
    a, b, c = st.columns(3)
    tenure = a.slider("Tenure in months", 0, 72, 5)
    monthly = b.number_input("Monthly charges", 0., 120., 79.5)
    total = c.number_input("Total charges", 0., 9000., 395.)
    contract = a.selectbox("Contract", list(levels["Contract"]))
    internet = b.selectbox("Internet service", list(levels["InternetService"]), index=1)
    payment = c.selectbox("Payment method", list(levels["PaymentMethod"]), index=2)
    addon = ["No internet service"] if internet == "No" else ["No", "Yes"]
    billing = a.selectbox("Paperless billing", ["Yes", "No"])
    support = b.selectbox("Technical support", addon)
    security = c.selectbox("Online security", addon)
    customer = Customer(tenure=tenure, MonthlyCharges=monthly, TotalCharges=total,
        Contract=contract, InternetService=internet, PaymentMethod=payment,
        PaperlessBilling=billing, TechSupport=support, OnlineSecurity=security)
    out = explain_customer(customer)
    st.divider()
    left, right = st.columns([2, 3])
    left.metric("Estimated churn probability", f"{out['probability']:.1%}", border=True)
    left.progress(out["probability"])
    left.subheader("Review for outreach" if out["review"] else "Below review threshold")
    left.caption(f"Review starts at {out['threshold']:.0%}. This demo uses historical sample data.")
    row = customer.model_dump()
    effects = out["shap_log_odds"]
    left.markdown("**Suggested next steps**")
    for action in out["actions"]:
        left.write("• " + action)
    left.caption("Rule-based guidance for human review. No action is sent automatically.")
    right.subheader("What moved the score?")
    top = list(effects)[:5]
    chart = pd.DataFrame({"Factor": [LABELS[k] for k in top],
                          "Value": [str(row[k]) for k in top],
                          "Impact": [effects[k] for k in top]})
    right.vega_lite_chart(chart, {
        "height": 255,
        "mark": {"type": "bar", "size": 24},
        "encoding": {
            "y": {"field": "Factor", "type": "nominal", "sort": None,
                  "axis": {"title": None, "labelLimit": 145, "labelFontSize": 12}},
            "x": {"field": "Impact", "type": "quantitative", "title": "SHAP value (log-odds)"},
            "color": {"condition": {"test": "datum.Impact > 0", "value": "#c35331"},
                      "value": "#0d9488"},
            "tooltip": [{"field": "Factor", "type": "nominal"},
                        {"field": "Value", "type": "nominal"},
                        {"field": "Impact", "type": "quantitative", "format": "+.3f"}]
        }
    }, width="stretch")
    right.caption("Top five SHAP values in log-odds relative to training customers. "
                  "Right raises the score and left lowers it. These are associations.")
    with st.expander("See all nine factors and the calculation"):
        st.dataframe(pd.DataFrame([{"Factor": LABELS[k], "Value": str(row[k]),
                                    "SHAP (log-odds)": round(v, 4)} for k, v in effects.items()]),
                     hide_index=True)
        base = out["base_log_odds"]
        delta = sum(effects.values())
        st.write(f"Training mean {base:.3f} + combined impact ({delta:+.3f}) "
                 f"= {base + delta:.3f} log-odds. Applying the logistic function gives "
                 f"{out['probability']:.1%}.")
    st.download_button("Download prediction", json.dumps(out, indent=2), "prediction.json")
with performance:
    r = json.loads((ROOT / "reports/results.json").read_text())
    m = r["metrics"]
    st.subheader(f"Held-out evaluation · {r['test']:,} customers")
    for col, key in zip(st.columns(4), ["roc_auc", "precision", "recall", "f1"]):
        col.metric(key.upper().replace("_"," "), f"{m[key]:.3f}")
    st.dataframe(pd.DataFrame(m["confusion_matrix"], index=["Stayed", "Churned"],
                              columns=["Below threshold", "Flagged for review"]))
    st.write(f"Accuracy {m['accuracy']:.1%} vs {r['majority']['accuracy']:.1%} for always predicting no churn.")
    st.caption("Logistic regression with a validation-selected F1 threshold. Random split, no future-period validation.")

with insights:
    st.subheader("Where did customers leave most often?")
    groups = {"Contract": "Contract", "Internet service": "InternetService",
              "Payment method": "PaymentMethod", "Tenure (months)": "Tenure",
              "Monthly charges": "Charges"}
    choice = st.selectbox("Compare by", list(groups))
    summary = pd.read_csv(REPORT, keep_default_na=False)
    table = summary.loc[summary.Group == groups[choice]].drop(columns="Group").copy()
    table["Churn (%)"] = (100 * table.Churned / table.Customers).round(2)
    n, lost = table.Customers.sum(), table.Churned.sum()
    a, b, c = st.columns(3)
    a.metric("Customers", f"{n:,}")
    b.metric("Churned", f"{lost:,}")
    c.metric("Overall churn", f"{lost/n:.1%}")
    st.bar_chart(table, x="Segment", y="Churn (%)", color="#0d9488", sort=False)
    st.dataframe(table, hide_index=True)
    st.caption("IBM Telco sample · Historical outcomes across all splits. Group differences do not establish cause.")

batch = None
with queue:
    st.subheader("Prioritize customers for review")
    st.write("Use sample data only. Upload up to 10,000 rows (5 MB). Record 1 is the first row after the header.")
    example = json.loads((ROOT / "example.json").read_text())
    demo = pd.DataFrame([dict(example, Contract=k) for k in levels["Contract"]])
    st.download_button("Download sample CSV", demo.to_csv(index=False), "customers.csv", "text/csv")
    upload = st.file_uploader("Upload the nine template columns", type=["csv"])
    if upload is None:
        st.caption("Previewing three sample contracts with identical billing and service details.")
    try:
        batch = rank_csv(upload.getvalue() if upload is not None else demo.to_csv(index=False).encode(),
                         include_features=True)
        ranked = batch[["Record", "Probability", "Review", "Contract", "Monthly charges"]]
    except (ValueError, csv.Error) as exc:
        st.error(str(exc) if not isinstance(exc, UnicodeError) else "Save your CSV as UTF-8.")
    else:
        flagged = ranked[ranked.Review]
        a, b, c = st.columns(3)
        a.metric("Scored", f"{len(ranked):,}")
        b.metric(f"At or above {read_model()['threshold']:.0%}", f"{len(flagged):,}")
        c.metric("Monthly charges of flagged accounts", f"{flagged['Monthly charges'].sum():,.2f}")
        st.caption("Charges are the sum billed to flagged accounts. Actual losses may differ.")
        pool = flagged if st.checkbox("Only show flagged accounts") else ranked
        if pool.empty:
            st.info("No customers meet the review threshold.")
        else:
            count = st.number_input("Review capacity", 1, len(pool), min(50, len(pool)), key=f"capacity_{len(pool)}") if len(pool) > 1 else 1
            shortlist = pool.head(count)
            st.dataframe(shortlist.assign(Probability=shortlist.Probability.map("{:.1%}".format)), hide_index=True)
            st.download_button("Export shortlist", shortlist.to_csv(index=False), "review.csv", "text/csv")
        economics, health = st.tabs(["Campaign ROI", "Drift monitoring"])
        with economics:
            if pool.empty:
                st.info("Choose a nonempty shortlist to calculate campaign returns.")
            else:
                campaign(shortlist)
        with health:
            monitor(batch)

with performance:
    st.divider()
    st.subheader("Model comparison")
    experiment = json.loads((ROOT / "reports/benchmark.json").read_text())
    scores = pd.DataFrame(experiment["results"]).sort_values("auc", ascending=False)
    st.caption(f"Five training folds · {experiment['train']:,} customers · All alternatives add log(1 + tenure).")
    st.dataframe(scores[["name", "auc", "ap"]].rename(columns={
        "name": "Model", "auc": "Mean ROC-AUC", "ap": "Mean average precision"
    }).round(4), hide_index=True)
    st.write(f"Validation on {experiment['validation']:,} customers compares the original model "
             "with the highest cross-validation ROC-AUC alternative.")
    st.dataframe(scores.dropna(subset=["validation_auc"])[["name", "validation_auc", "validation_ap"]]
                 .rename(columns={"name": "Model", "validation_auc": "Validation ROC-AUC",
                                  "validation_ap": "Validation average precision"}).round(4),
                 hide_index=True)
    st.caption("The experiment does not change customer scores or evaluate challengers on the test set.")

with simulator:
    render(customer)

with advisor:
    assistant(row, out, batch, upload is None)
