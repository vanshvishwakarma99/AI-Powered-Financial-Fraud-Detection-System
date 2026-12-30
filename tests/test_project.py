from fastapi.testclient import TestClient

from api import app
from screener.data import generate
from screener.features import build_features

NORMAL = dict(amount=600, category="grocery", hour=14, is_foreign=0, new_device=0,
              prior_txns=40, amount_ratio=1.0, txns_24h=0)
SUSPICIOUS = dict(amount=25000, category="electronics", hour=3, is_foreign=1,
                  new_device=1, prior_txns=40, amount_ratio=18.0, txns_24h=4)


def test_features_use_only_past_rows():
    df = generate(n=500, customers=20)
    out = build_features(df)
    first = out.groupby("customer_id").head(1)
    assert (first.prior_txns == 0).all()
    assert (first.amount_ratio == 1.0).all()
    assert len(out) == len(df)


def test_api_ranks_suspicious_higher():
    client = TestClient(app)
    a = client.post("/score", json=NORMAL).json()
    b = client.post("/score", json=SUSPICIOUS).json()
    assert a["decision"] == "APPROVE"
    assert b["decision"] != "APPROVE"
    assert b["fraud_score"] > a["fraud_score"]


def test_api_rejects_bad_input():
    r = TestClient(app).post("/score", json={**NORMAL, "amount": -5})
    assert r.status_code == 422
    
    
def test_health_and_model_info():
    client = TestClient(app)
    assert client.get("/health").json() == {"status": "ok"}
    assert 0 < client.get("/model").json()["classifier_threshold"] <= 1


def test_batch_matches_single_scoring():
    client = TestClient(app)
    body = client.post("/score/batch", json=[NORMAL, SUSPICIOUS]).json()
    assert body["results"][0] == client.post("/score", json=NORMAL).json()
    assert sum(body["summary"].values()) == 2


def test_batch_rejects_empty_and_oversized():
    client = TestClient(app)
    assert client.post("/score/batch", json=[]).status_code == 422
    assert client.post("/score/batch", json=[NORMAL] * 101).status_code == 422
