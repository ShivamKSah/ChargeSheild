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


def review_transaction(txn_id):
    return {
        **LEGIT_LIKE,
        "txn_id": txn_id,
        "amount_dev_from_avg": 4,
        "merchant_risk_tier": 2,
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


def test_review_score_auto_creates_open_case():
    txn = review_transaction("txn_review_auto_create")
    score = client.post("/score", json=txn)
    assert score.status_code == 200
    assert score.json()["decision"] == "review"
    cases = client.get("/cases?status=open").json()
    matching = [case for case in cases if case["txn_id"] == txn["txn_id"]]
    assert matching and matching[0]["status"] == "open"
    assert matching[0]["fraud_probability"] == score.json()["fraud_probability"]


def test_case_detail_includes_transaction_and_shap():
    txn = review_transaction("txn_review_detail")
    client.post("/score", json=txn)
    case = next(case for case in client.get("/cases").json() if case["txn_id"] == txn["txn_id"])
    detail = client.get(f"/cases/{case['case_id']}")
    assert detail.status_code == 200
    body = detail.json()
    assert body["transaction"]["txn_id"] == txn["txn_id"]
    assert len(body["score"]["signal_contributions"]) == 9


def test_case_approve_sets_resolved_state():
    txn = review_transaction("txn_review_approve")
    client.post("/score", json=txn)
    case = next(case for case in client.get("/cases").json() if case["txn_id"] == txn["txn_id"])
    resolved = client.post(f"/cases/{case['case_id']}/resolve", json={"action": "approve", "note": "Reviewed"})
    assert resolved.status_code == 200
    assert resolved.json()["status"] == "approved"
    assert resolved.json()["resolved_at"] is not None


def test_case_override_block_sets_resolved_state():
    txn = review_transaction("txn_review_override_block")
    client.post("/score", json=txn)
    case = next(case for case in client.get("/cases").json() if case["txn_id"] == txn["txn_id"])
    resolved = client.post(f"/cases/{case['case_id']}/resolve", json={"action": "override_block", "note": "Escalated"})
    assert resolved.status_code == 200
    assert resolved.json()["status"] == "overridden_block"


def test_case_resolution_is_audited():
    txn = review_transaction("txn_review_audit")
    client.post("/score", json=txn)
    case = next(case for case in client.get("/cases").json() if case["txn_id"] == txn["txn_id"])
    client.post(f"/cases/{case['case_id']}/resolve", json={"action": "approve", "note": "Logged"})
    audit = client.get("/audit-log?type=case_resolution&limit=20")
    assert audit.status_code == 200
    assert any(row["txn_id"] == txn["txn_id"] for row in audit.json())
