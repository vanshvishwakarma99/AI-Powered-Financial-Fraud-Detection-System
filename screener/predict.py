"""Scoring logic shared by the Streamlit app and the API."""
from functools import lru_cache

import joblib
import pandas as pd

from .data import ROOT
from .features import FEATURES


@lru_cache
def load():
    return (joblib.load(ROOT / "data" / "scaler.pkl"),
            joblib.load(ROOT / "data" / "model.pkl"))


def score(txn: dict) -> dict:
    scaler, model = load()
    x = scaler.transform(pd.DataFrame([txn])[FEATURES])
    prob = float(model["classifier"].predict_proba(x)[0, 1])
    anomaly = float(-model["anomaly"].score_samples(x)[0])
    flagged = prob >= model["clf_threshold"]
    unusual = anomaly >= model["anomaly_threshold"]
    decision = "BLOCK" if flagged and unusual else "REVIEW" if flagged or unusual else "APPROVE"
    return {"fraud_score": round(prob, 4), "anomaly_score": round(anomaly, 4),
            "decision": decision}
    
def score_many(rows: list[dict]) -> list[dict]:
    return [score(row) for row in rows]


def model_info() -> dict:
    model = load()[1]
    return {"classifier": type(model["classifier"]).__name__,
            "classifier_threshold": round(model["clf_threshold"], 4),
            "anomaly_threshold": round(model["anomaly_threshold"], 4)}
