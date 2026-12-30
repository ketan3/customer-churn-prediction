import csv
import json
from api.batch import rank_csv
from src.segments import REPORT
import streamlit as st
import pandas as pd
from api.main import Customer, predict
from src.predict import ROOT, read_model

st.set_page_config(page_title="Retention desk", layout="wide")
st.caption("TELCO    /    CUSTOMER ANALYTICS")
st.title("Retention desk")
review, insights, queue, performance = st.tabs(
    ["Customer review", "Churn trends", "Batch review", "Model performance"])
levels = read_model()["categories"]
with review:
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
    out = predict(Customer(tenure=tenure, MonthlyCharges=monthly, TotalCharges=total,
        Contract=contract, InternetService=internet, PaymentMethod=payment,
        PaperlessBilling=billing, TechSupport=support, OnlineSecurity=security))
    st.divider()
    left, right = st.columns([2, 3])
    left.metric("Estimated churn probability", f"{out['probability']:.1%}")
    left.progress(out["probability"])
    left.subheader("Review for outreach" if out["review"] else "Below review threshold")
    left.caption(f"Review starts at {out['threshold']:.0%}. This demo uses historical sample data.")
    right.markdown("**Largest contributions to the score**")
    effects = pd.Series(out["contributions"]).sort_values(key=abs, ascending=False).head(4)
    right.dataframe(effects.rename("Log-odds contribution").to_frame().round(3))
    right.caption("Positive values raise the model score. These associations do not establish cause.")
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
        ranked = rank_csv(upload.getvalue() if upload is not None else demo.to_csv(index=False).encode())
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
