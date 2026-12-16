from pathlib import Path
from hashlib import sha256
from urllib.request import urlopen
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "data/raw/customer_churn.csv"
URL = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
DIGEST = "16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91"
NUM = ["tenure", "MonthlyCharges", "TotalCharges"]
CAT = ["Contract", "InternetService", "PaymentMethod", "PaperlessBilling", "TechSupport", "OnlineSecurity"]


def load():
    if not CSV.exists():
        raw = urlopen(URL, timeout=45).read()
        if sha256(raw).hexdigest() != DIGEST:
            raise ValueError("Source changed. Review IBM CSV before training.")
        CSV.parent.mkdir(exist_ok=True, parents=True)
        CSV.write_bytes(raw)
    df = pd.read_csv(CSV)
    if not df.customerID.is_unique or set(df.Churn) != {"Yes", "No"} or df.Churn.isna().any():
        raise ValueError("Check customer IDs and labels")
    blank = df.TotalCharges.astype(str).str.strip().eq("")
    df.loc[blank & df.tenure.eq(0), "TotalCharges"] = "0"
    df["TotalCharges"] = pd.to_numeric(df.TotalCharges)
    if df[NUM + CAT].isna().any().any():
        raise ValueError("Unexpected missing predictors")
    return df
