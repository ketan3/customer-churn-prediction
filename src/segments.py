"""Regenerate the offline dashboard summary with python -m src.segments."""
import pandas as pd
from .preprocessing import ROOT, load

REPORT = ROOT / "reports" / "segments.csv"


def summarize(frame):
    df = frame.assign(
        left=frame.Churn.eq("Yes"),
        Tenure=pd.cut(frame.tenure, [-1, 6, 12, 24, 48, 72],
                      labels=["0-6", "7-12", "13-24", "25-48", "49-72"]),
        Charges=pd.cut(frame.MonthlyCharges, [-1, 40, 60, 80, 100, 120],
                       labels=["0-40", ">40-60", ">60-80", ">80-100", ">100-120"])
    )
    if df[["Tenure", "Charges"]].isna().any().any():
        raise ValueError("Extend the bins to include all customers")
    parts = []
    for col in ["Contract", "InternetService", "PaymentMethod", "Tenure", "Charges"]:
        counts = df.groupby(col, observed=True).left.agg(["size", "sum"])
        counts.columns = ["Customers", "Churned"]
        counts.index.name = "Segment"
        parts.append(counts.reset_index().assign(Group=col))
    return pd.concat(parts, ignore_index=True)


if __name__ == "__main__":
    summarize(load()).to_csv(REPORT, index=False, lineterminator="\n")
