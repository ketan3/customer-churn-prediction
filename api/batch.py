"""CSV handling for the retention desk. Keep identifiers out of downloads."""
import csv
from io import StringIO
import pandas as pd
from .main import Customer, predict

LIMIT = 10_000
FIELDS = list(Customer.model_fields)


def rank_csv(raw, *, include_features=False):
    if len(raw) > 5_000_000:
        raise ValueError("Upload a CSV of 5 MB or less.")
    reader = csv.reader(StringIO(raw.decode("utf-8-sig")), strict=True)
    header = next(reader, [])
    if len(header) != len(FIELDS) or set(header) != set(FIELDS):
        raise ValueError("Use exactly the nine template columns, once each.")
    results = []
    for number, values in enumerate(reader, 1):
        if number > LIMIT:
            raise ValueError("The limit is 10,000 records.")
        if len(values) != len(header):
            raise ValueError(f"Record {number} has the wrong number of fields.")
        row = dict(zip(header, values))
        try:
            row["tenure"] = int(row["tenure"])
            for key in ["MonthlyCharges", "TotalCharges"]:
                row[key] = float(row[key])
            customer = Customer(**row)
        except ValueError:
            raise ValueError(f"Check numbers and service options in record {number}.") from None
        out = predict(customer)
        results.append({**(row if include_features else {}),
                        "Record": number, "Probability": out["probability"],
                        "Review": out["review"], "Contract": customer.Contract,
                        "Monthly charges": customer.MonthlyCharges})
    if not results:
        raise ValueError("Add at least one customer to the template.")
    return pd.DataFrame(results).sort_values("Probability", ascending=False, kind="stable")
