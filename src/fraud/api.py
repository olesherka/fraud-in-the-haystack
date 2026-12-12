"""FastAPI scoring service.

Endpoints
---------
GET  /health   liveness + model version + threshold
POST /predict  one transaction -> fraud probability and decision (block / approve)
POST /predict/batch  up to 1,000 transactions

Run locally:  uvicorn fraud.api:app --app-dir src --port 8000
Docs:         http://127.0.0.1:8000/docs
"""
from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .model import FraudScorer
from .paths import MODELS

MODEL_DIR = Path(os.environ.get("MODEL_DIR", MODELS))


class Transaction(BaseModel):
    """One card transaction in the public ULB format. Either `Time` (seconds since the
    start of the stream) or `hour` (0-23) must be given; `Amount` is in euros."""

    model_config = ConfigDict(extra="forbid")

    Time: float | None = Field(default=None, ge=0, description="seconds since the first transaction")
    hour: int | None = Field(default=None, ge=0, le=23, description="hour of day, 0-23")
    Amount: float = Field(ge=0, le=1_000_000, description="transaction amount in EUR")
    V1: float
    V2: float
    V3: float
    V4: float
    V5: float
    V6: float
    V7: float
    V8: float
    V9: float
    V10: float
    V11: float
    V12: float
    V13: float
    V14: float
    V15: float
    V16: float
    V17: float
    V18: float
    V19: float
    V20: float
    V21: float
    V22: float
    V23: float
    V24: float
    V25: float
    V26: float
    V27: float
    V28: float

    @model_validator(mode="after")
    def time_or_hour(self):
        if self.Time is None and self.hour is None:
            raise ValueError("either 'Time' or 'hour' is required")
        return self

    def as_record(self) -> dict:
        d = self.model_dump()
        if d["hour"] is None:
            d["hour"] = int(d["Time"] // 3600) % 24
        d.pop("Time")
        return d


class Prediction(BaseModel):
    fraud_probability: float
    decision: str
    threshold: float
    model_version: str


class Batch(BaseModel):
    transactions: list[Transaction] = Field(min_length=1, max_length=1000)


app = FastAPI(title="Fraud in the Haystack - scoring API", version="1.0.0")
_scorer: FraudScorer | None = None


def get_scorer() -> FraudScorer:
    global _scorer
    if _scorer is None:
        _scorer = FraudScorer(MODEL_DIR)
    return _scorer


@app.get("/health")
def health() -> dict:
    try:
        s = get_scorer()
    except Exception as exc:  # model file missing or unreadable
        raise HTTPException(status_code=503, detail=f"model not loaded: {exc}") from exc
    return {"status": "ok", "model_version": s.version, "threshold": s.threshold}


@app.post("/predict", response_model=Prediction)
def predict(tx: Transaction) -> Prediction:
    return Prediction(**get_scorer().decide([tx.as_record()])[0])


@app.post("/predict/batch", response_model=list[Prediction])
def predict_batch(batch: Batch) -> list[Prediction]:
    return [Prediction(**r) for r in get_scorer().decide([t.as_record() for t in batch.transactions])]
