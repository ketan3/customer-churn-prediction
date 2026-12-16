import json
import streamlit as st
import pandas as pd
from api.main import Customer, predict
from src.predict import ROOT, read_model

st.set_page_config(page_title="Retention desk", layout="wide")
st.caption("TELCO    /    CUSTOMER ANALYTICS")
st.title("Retention desk")
review, performance = st.tabs(["Customer review", "Model performance"])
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
