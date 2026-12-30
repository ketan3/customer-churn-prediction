"""Run from project root with python -m src.train."""
import json
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (roc_auc_score, average_precision_score, confusion_matrix,
                             accuracy_score, precision_score, recall_score, f1_score)
from .preprocessing import load, ROOT, NUM, CAT


def evaluate(y, scores, threshold):
    pred = scores >= threshold
    return dict(roc_auc=roc_auc_score(y, scores), average_precision=average_precision_score(y, scores),
                accuracy=accuracy_score(y, pred), precision=precision_score(y, pred, zero_division=0),
                recall=recall_score(y, pred), f1=f1_score(y, pred),
                confusion_matrix=confusion_matrix(y, pred).tolist())


def train():
    df = load()
    X, y = df[NUM + CAT], df.Churn.eq("Yes").astype(int)
    dev, test, yd, yt = train_test_split(X, y, test_size=.2, random_state=42, stratify=y)
    fit, val, yf, yv = train_test_split(dev, yd, test_size=.2, random_state=42, stratify=yd)
    results = {}
    for name, estimator in [
        ("logistic", LogisticRegression(max_iter=1500)),
        ("forest", RandomForestClassifier(n_estimators=200, min_samples_leaf=8, random_state=42))
    ]:
        prep = ColumnTransformer([("num", StandardScaler(), NUM),
                                  ("cat", OneHotEncoder(handle_unknown="ignore"), CAT)])
        pipeline = make_pipeline(prep, estimator).fit(fit, yf)
        scores = pipeline.predict_proba(val)[:, 1]
        results[name] = roc_auc_score(yv, scores)
        if name == "logistic":
            # Ship the transparent model. Forest is a validation benchmark.
            model = pipeline
            threshold = max([i / 100 for i in range(10, 91)],
                            key=lambda t: f1_score(yv, scores >= t))
    test_scores = model.predict_proba(test)[:, 1]
    report = dict(rows=len(df), train=len(fit), validation=len(val), test=len(test),
                  validation_auc=results, threshold=threshold, metrics=evaluate(yt, test_scores, threshold),
                  majority=evaluate(yt, np.zeros(len(yt)), .5))
    scaler = model[0].named_transformers_["num"]
    weights = model[1].coef_[0]
    params = dict(intercept=model[1].intercept_[0], threshold=threshold, numeric={}, categories={})
    for i, col in enumerate(NUM):
        params["numeric"][col] = [scaler.mean_[i], scaler.scale_[i], weights[i]]
    offset = len(NUM)
    for col, levels in zip(CAT, model[0].named_transformers_["cat"].categories_):
        params["categories"][col] = dict(zip(levels, weights[offset:offset + len(levels)]))
        offset += len(levels)
    # Group one-hot columns by original field for interventional linear SHAP.
    params["frequencies"] = {col: fit[col].value_counts(normalize=True).to_dict() for col in CAT}
    from .predict import score
    portable = [score(row, params)["probability"] for row in test.to_dict("records")]
    np.testing.assert_allclose(portable, test_scores, atol=1e-10)
    from .impact import reference
    for path, obj in [("reports/reference.json", reference(fit, params)),
                      ("models/model.json", params), ("reports/results.json", report)]:
        dest = ROOT / path
        dest.parent.mkdir(exist_ok=True)
        dest.write_text(json.dumps(obj, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    train()
