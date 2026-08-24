"""
Run with: pytest tests/ -v
Requires the model to be trained first: python -m app.model
"""
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

FRAUD_LIKE = {
    "txn_id": "txn_test_fraud", "amount_inr": 18000, "velocity_1h": 7,
    "amount_dev_from_avg": 3.8, "new_device_flag": 1, "new_geo_flag": 1,
    "txn_hour": 2, "merchant_risk_tier": 3, "ip_billing_mismatch": 1,
    "cvv_retry_count": 4,
}

LEGIT_LIKE = {
    "txn_id": "txn_test_legit", "amount_inr": 650, "velocity_1h": 0,
    "amount_dev_from_avg": 0.1, "new_device_flag": 0, "new_geo_flag": 0,
    "txn_hour": 15, "merchant_risk_tier": 1, "ip_billing_mismatch": 0,
    "cvv_retry_count": 0,
}


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_metrics_present():
    r = client.get("/metrics")
    assert r.status_code == 200
    body = r.json()
    for key in ("precision", "recall", "f1", "roc_auc", "cost_analysis_inr"):
        assert key in body


def test_score_fraud_like_flags_high_risk():
    r = client.post("/score", json=FRAUD_LIKE)
    assert r.status_code == 200
    body = r.json()
    assert body["decision"] in ("block", "review")
    assert body["fraud_probability"] > 0.5


def test_score_legit_like_allows():
    r = client.post("/score", json=LEGIT_LIKE)
    assert r.status_code == 200
    body = r.json()
    assert body["decision"] == "allow"
    assert body["fraud_probability"] < 0.5


def test_evidence_endpoint():
    r = client.post("/evidence", json={
        "txn_id": "txn_test_legit", "customer_name": "Test User",
        "order_id": "ord_1", "delivery_confirmed": True,
        "customer_ip_country": "IN", "billing_country": "IN",
    })
    assert r.status_code == 200
    body = r.json()
    assert body["recommended_response"] in ("dispute", "accept_liability")
    assert len(body["evidence_items"]) >= 1


def test_audit_log_records_decisions():
    client.post("/score", json=LEGIT_LIKE)
    r = client.get("/audit-log?limit=5")
    assert r.status_code == 200
    assert isinstance(r.json(), list)
    assert len(r.json()) >= 1


def test_score_returns_shap_contributions():
    r = client.post("/score", json=FRAUD_LIKE)
    body = r.json()
    assert len(body["signal_contributions"]) == 9
    assert all("direction" in c for c in body["signal_contributions"])


def test_batch_scoring():
    r = client.post("/score/batch", json={"transactions": [FRAUD_LIKE, LEGIT_LIKE]})
    assert r.status_code == 200
    body = r.json()
    assert body["summary"]["total"] == 2
    assert len(body["results"]) == 2


def test_batch_scoring_rejects_oversized_batch():
    r = client.post("/score/batch", json={"transactions": [LEGIT_LIKE] * 2001})
    assert r.status_code == 400


def test_simulate_next_returns_scored_transaction():
    r = client.get("/simulate/next")
    assert r.status_code == 200
    body = r.json()
    assert "transaction" in body and "result" in body
    assert body["result"]["decision"] in ("allow", "review", "block")


def test_threshold_curve():
    r = client.get("/threshold-curve")
    assert r.status_code == 200
    body = r.json()
    assert len(body["sweep"]) > 10
    assert "current_threshold" in body


def test_baseline_comparison_shows_model_beats_naive_rule():
    r = client.get("/baseline-comparison")
    assert r.status_code == 200
    body = r.json()
    assert body["model"]["f1"] > body["baseline"]["f1"]


def test_reason_codes_and_audit_filters():
    body = client.post("/score", json=FRAUD_LIKE).json()
    assert isinstance(body["reason_codes"], list)
    r = client.get("/audit-log?type=score&decision=block&limit=5")
    assert r.status_code == 200
    assert all(row["type"] == "score" and row["output"].get("decision") == "block" for row in r.json())


def test_counterfactual_from_audited_transaction():
    client.post("/score", json=FRAUD_LIKE)
    r = client.post("/score/counterfactual", json={"txn_id": FRAUD_LIKE["txn_id"]})
    assert r.status_code == 200
    assert isinstance(r.json(), list)
    if r.json():
        assert {"feature", "current_value", "needed_value", "would_flip_to"} <= set(r.json()[0])


def test_cases_and_evidence_pdf():
    r = client.get("/cases")
    assert r.status_code == 200
    assert isinstance(r.json(), list)
    client.post("/evidence", json={
        "txn_id": LEGIT_LIKE["txn_id"], "customer_name": "Test User", "order_id": "ord_pdf",
        "dispute_deadline": "2026-08-30",
    })
    pdf = client.get(f"/evidence/{LEGIT_LIKE['txn_id']}/pdf")
    assert pdf.status_code == 200
    assert pdf.headers["content-type"] == "application/pdf"
    assert pdf.content.startswith(b"%PDF")
