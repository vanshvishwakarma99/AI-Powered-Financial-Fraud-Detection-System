"""Train a classifier and an anomaly detector, using a time-ordered split."""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             precision_recall_curve, precision_score,
                             recall_score, roc_auc_score)
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import CSV_PATH, ROOT
from .features import FEATURES, NUMERIC, build_features


def preprocessor():
    return ColumnTransformer([
        ("num", StandardScaler(), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["category"]),
    ])


def best_threshold(y, scores) -> float:
    """Threshold with the highest F1 on validation data."""
    p, r, t = precision_recall_curve(y, scores)
    f1 = 2 * p[:-1] * r[:-1] / (p[:-1] + r[:-1] + 1e-12)
    return float(t[f1.argmax()])


def evaluate(y, scores, threshold) -> dict:
    pred = scores >= threshold
    return {
        "pr_auc": round(float(average_precision_score(y, scores)), 3),
        "roc_auc": round(float(roc_auc_score(y, scores)), 3),
        "precision": round(float(precision_score(y, pred, zero_division=0)), 3),
        "recall": round(float(recall_score(y, pred)), 3),
        "confusion_matrix": confusion_matrix(y, pred).tolist(),
    }


def main() -> None:
    df = build_features(pd.read_csv(CSV_PATH))
    a, b = int(len(df) * 0.6), int(len(df) * 0.8)
    train, val, test = df.iloc[:a], df.iloc[a:b], df.iloc[b:]

    candidates = {
        "logistic_regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "random_forest": RandomForestClassifier(
            n_estimators=200, min_samples_leaf=5, class_weight="balanced_subsample",
            n_jobs=-1, random_state=42),
    }
    scaler = preprocessor()
    X_train = scaler.fit_transform(train[FEATURES])
    X_val, X_test = scaler.transform(val[FEATURES]), scaler.transform(test[FEATURES])

    models, val_scores = {}, {}
    for name, model in candidates.items():
        models[name] = model.fit(X_train, train.is_fraud)
        val_scores[name] = average_precision_score(
            val.is_fraud, model.predict_proba(X_val)[:, 1])
    best = max(val_scores, key=val_scores.get)  # chosen on validation, not test

    clf = models[best]
    clf_threshold = best_threshold(val.is_fraud, clf.predict_proba(X_val)[:, 1])

    # Unsupervised: never sees labels while fitting.
    iso = IsolationForest(n_estimators=200, random_state=42)
    iso.fit(X_train)
    # Flag the most unusual 2% (cut-off taken from validation scores).
    iso_threshold = float(np.quantile(-iso.score_samples(X_val), 0.98))

    metrics = {
        "selected_classifier": best,
        "validation_pr_auc": {k: round(float(v), 3) for k, v in val_scores.items()},
        "test_fraud_rate": round(float(test.is_fraud.mean()), 4),
        "test_classifier": evaluate(
            test.is_fraud, clf.predict_proba(X_test)[:, 1], clf_threshold),
        "test_isolation_forest": evaluate(
            test.is_fraud, -iso.score_samples(X_test), iso_threshold),
    }

    out = ROOT / "data"
    joblib.dump(scaler, out / "scaler.pkl")
    joblib.dump({"classifier": clf, "clf_threshold": clf_threshold,
                 "anomaly": iso, "anomaly_threshold": iso_threshold}, out / "model.pkl")
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
