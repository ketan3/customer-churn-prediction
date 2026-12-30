"""Campaign assumptions and input distribution checks, independent of the UI."""
import pandas as pd
from .preprocessing import NUM, CAT
from .predict import score

CUTS = {"tenure": [6, 12, 24, 48], "MonthlyCharges": [40, 60, 80, 100],
        "TotalCharges": [250, 1000, 2500, 5000], "Probability": [.2, .4, .6, .8]}


def impact(rows, success, months, margin, cost):
    """Success is the fraction of otherwise lost customers retained by outreach."""
    if not (0 <= success <= 1 and 0 <= margin <= 1 and months >= 1 and cost >= 0):
        raise ValueError("Check campaign assumptions.")
    exposure = (rows["Probability"] * rows["Monthly charges"]).sum() * months
    spend = len(rows) * cost
    value = exposure * margin
    net = value * success - spend
    return dict(saved=rows["Probability"].sum() * success, spend=spend,
                revenue=exposure * success, net=net,
                roi=net / spend if spend else None,
                break_even=spend / value if value else None)


def profile(frame):
    if frame.empty:
        raise ValueError("No rows to compare.")
    distributions = {}
    for name in NUM + CAT + ["Probability"]:
        values = frame[name]
        if name in CUTS:
            values = pd.cut(values, [-float("inf"), *CUTS[name], float("inf")]).astype(str)
        distributions[name] = values.value_counts(normalize=True).to_dict()
    return dict(count=len(frame), mean_score=float(frame.Probability.mean()),
                distributions=distributions)


def reference(fit, model):
    probabilities = [score(r, model)["probability"] for r in fit.to_dict("records")]
    return profile(fit.assign(Probability=probabilities))


def compare(current, baseline):
    rows = []
    for name, expected in baseline["distributions"].items():
        observed = current["distributions"][name]
        changes = {k: observed.get(k, 0) - expected.get(k, 0)
                   for k in sorted(set(expected) | set(observed))}
        key = max(changes, key=lambda k: abs(changes[k]))
        rows.append({"Field": name, "Distance": sum(map(abs, changes.values())) / 2,
                     "Largest shift": key, "Training %": expected.get(key, 0) * 100,
                     "Batch %": observed.get(key, 0) * 100})
    return pd.DataFrame(rows).sort_values("Distance", ascending=False, kind="stable")
