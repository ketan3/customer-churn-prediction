"""Run python -m src.benchmark. Use --extended with XGBoost and CatBoost installed."""
import argparse
import json

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

from .preprocessing import CAT, NUM, ROOT, load


def candidates(extended):
    yield "Original logistic", LogisticRegression(max_iter=1500)
    for c in (0.01, 0.1, 1, 10):
        yield f"Logistic C={c}", LogisticRegression(C=c, max_iter=1500)
    for leaf in (4, 12):
        yield f"Forest min leaf={leaf}", RandomForestClassifier(
            n_estimators=200, min_samples_leaf=leaf, random_state=42, n_jobs=2)
    for leaves in (4, 8, 16):
        for steps in (60, 120):
            yield f"HistBoost leaves={leaves} rounds={steps}", HistGradientBoostingClassifier(
                max_leaf_nodes=leaves, max_iter=steps, learning_rate=0.05,
                early_stopping=False, random_state=42)
    if extended:
        from xgboost import XGBClassifier
        from catboost import CatBoostClassifier
        for depth in (3, 5):
            yield f"XGBoost depth={depth}", XGBClassifier(
                max_depth=depth, n_estimators=120, learning_rate=0.05, random_state=42, n_jobs=2)
            yield f"CatBoost depth={depth}", CatBoostClassifier(
                depth=depth, iterations=120, learning_rate=0.05, random_seed=42,
                thread_count=2, verbose=False, allow_writing_files=False)


def benchmark(extended=False):
    df = load()
    y = df.Churn.eq("Yes").astype(int)
    dev, _, labels, _ = train_test_split(df[NUM + CAT], y, test_size=.2,
                                          stratify=y, random_state=42)
    dev = dev.assign(logTenure=np.log1p(dev.tenure))
    x, val, train_y, val_y = train_test_split(dev, labels, test_size=.2,
                                              stratify=labels, random_state=42)
    folds = StratifiedKFold(5, shuffle=True, random_state=42)
    models, results = {}, []
    for name, estimator in candidates(extended):
        numeric = NUM if not results else NUM + ["logTenure"]
        transform = ColumnTransformer([
            ("num", StandardScaler(), numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT)])
        models[name] = make_pipeline(transform, estimator)
        cv = cross_validate(models[name], x, train_y, cv=folds, error_score="raise",
                            scoring=["roc_auc", "average_precision"])
        results.append(dict(name=name, auc=float(cv["test_roc_auc"].mean()),
                            ap=float(cv["test_average_precision"].mean()),
                            folds=cv["test_roc_auc"].tolist()))
    best = max(results[1:], key=lambda r: r["auc"])
    for row in (results[0], best):
        probs = models[row["name"]].fit(x, train_y).predict_proba(val)[:, 1]
        row.update(validation_auc=roc_auc_score(val_y, probs),
                   validation_ap=average_precision_score(val_y, probs))
    return dict(train=len(x), validation=len(val), challenger=best["name"], results=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--extended", action="store_true")
    with threadpool_limits(limits=1):
        report = benchmark(parser.parse_args().extended)
    dest = ROOT / "reports" / "benchmark.json"
    dest.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(report["challenger"])
