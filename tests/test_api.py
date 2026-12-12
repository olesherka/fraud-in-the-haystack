"""API contract tests: health, decisions on known cases, and input validation."""
import pytest

fastapi = pytest.importorskip("fastapi")
from conftest import to_payload  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from fraud.api import app  # noqa: E402

client = TestClient(app)


def test_health_reports_model():
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert 0 < body["threshold"] < 1
    assert body["model_version"]


def test_known_frauds_are_blocked(samples):
    for _, row in samples[samples.Class == 1].iterrows():
        r = client.post("/predict", json=to_payload(row))
        assert r.status_code == 200
        assert r.json()["decision"] == "block"
        assert r.json()["fraud_probability"] > 0.5


def test_known_legitimate_are_approved(samples):
    for _, row in samples[samples.Class == 0].iterrows():
        r = client.post("/predict", json=to_payload(row))
        assert r.status_code == 200
        assert r.json()["decision"] == "approve"


def test_negative_amount_is_rejected(samples):
    payload = to_payload(samples.iloc[0])
    payload["Amount"] = -5.0
    assert client.post("/predict", json=payload).status_code == 422


def test_missing_feature_is_rejected(samples):
    payload = to_payload(samples.iloc[0])
    payload.pop("V14")
    assert client.post("/predict", json=payload).status_code == 422


def test_unknown_field_is_rejected(samples):
    payload = to_payload(samples.iloc[0])
    payload["customer_name"] = "should never be sent"
    assert client.post("/predict", json=payload).status_code == 422


def test_time_or_hour_required(samples):
    payload = to_payload(samples.iloc[0])
    payload.pop("Time")
    assert client.post("/predict", json=payload).status_code == 422
    payload["hour"] = 14
    assert client.post("/predict", json=payload).status_code == 200


def test_batch_matches_single(samples):
    payloads = [to_payload(r) for _, r in samples.iterrows()]
    batch = client.post("/predict/batch", json={"transactions": payloads}).json()
    single = [client.post("/predict", json=p).json() for p in payloads]
    assert [b["fraud_probability"] for b in batch] == pytest.approx([s["fraud_probability"] for s in single])
