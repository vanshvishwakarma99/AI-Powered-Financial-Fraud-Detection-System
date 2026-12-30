"""Scoring service. Run: uvicorn api:app --reload"""
from typing import Literal

from fastapi import FastAPI
from pydantic import BaseModel, Field
from fastapi.responses import RedirectResponse
from screener.predict import score

from fastapi import Body, FastAPI
from screener.predict import model_info, score, score_many

app = FastAPI(title="AI-Powered Financial Fraud Detection System")


class Transaction(BaseModel):
    amount: float = Field(gt=0)
    category: Literal["grocery", "fuel", "dining", "travel", "electronics", "online"]
    hour: int = Field(ge=0, le=23)
    is_foreign: int = Field(ge=0, le=1)
    new_device: int = Field(ge=0, le=1)
    prior_txns: int = Field(ge=0)
    amount_ratio: float = Field(gt=0, description="amount / customer's past average")
    txns_24h: int = Field(ge=0)


@app.post("/score")
def score_transaction(txn: Transaction):
    return score(txn.model_dump())

@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/model")
def model_details():
    return model_info()


@app.post("/score/batch")
def score_batch(txns: list[Transaction] = Body(min_length=1, max_length=100)):
    results = score_many([t.model_dump() for t in txns])
    summary = {d: sum(r["decision"] == d for r in results) for d in ("APPROVE", "REVIEW", "BLOCK")}
    return {"summary": summary, "results": results}

@app.get("/", include_in_schema=False)
def home():
    return RedirectResponse("/docs")