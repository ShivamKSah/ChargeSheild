import json
import io
import uuid
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.evidence import build_evidence_packet
from app.cases import create_case, get_case, list_cases, resolve_case
from app.schemas import (
    TransactionIn, RiskDecision, EvidenceRequest, EvidencePacket,
    BatchScoreRequest, BatchScoreResponse, SignalContribution, CaseResolution,
    CounterfactualRequest, Counterfactual,
)
from app.simulate import random_transaction

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "fraud_model.joblib"
METRICS_PATH = BASE_DIR / "models" / "metrics.json"
AUDIT_LOG_PATH = BASE_DIR / "models" / "audit_log.jsonl"

REVIEW_BAND = 0.15  # probability window above threshold routed to human review instead of auto-block

app = FastAPI(
    title="ChargeShield",
    description="Real-time fraud-spike detection & chargeback evidence responder",
    version="1.0.0",
)
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
)

_bundle = None
_explainer = None


def get_model():
    global _bundle
    if _bundle is None:
        if not MODEL_PATH.exists():
            raise HTTPException(500, "Model not trained yet — run `python -m app.model` first.")
        _bundle = joblib.load(MODEL_PATH)
    return _bundle


def get_explainer():
    global _explainer
    if _explainer is None:
        _explainer = shap.TreeExplainer(get_model()["model"])
    return _explainer


def log_decision(record: dict):
    AUDIT_LOG_PATH.parent.mkdir(exist_ok=True)
    with open(AUDIT_LOG_PATH, "a") as f:
        f.write(json.dumps(record) + "\n")


def score_row(txn: TransactionIn) -> RiskDecision:
    """Shared scoring path used by /score, /score/batch, and /simulate/next
    so the simulator can never drift from what the real endpoint does."""
    bundle = get_model()
    clf, features, threshold = bundle["model"], bundle["features"], bundle["threshold"]

    row = pd.DataFrame([txn.model_dump()])[features]
    proba = float(clf.predict_proba(row)[:, 1][0])

    if proba >= threshold + REVIEW_BAND:
        decision = "block"
    elif proba >= threshold:
        decision = "review"
    else:
        decision = "allow"

    shap_values = get_explainer().shap_values(row)
    sv = shap_values[0] if isinstance(shap_values, list) else shap_values
    sv = np.array(sv).reshape(-1)

    contributions = [
        SignalContribution(
            feature=f,
            value=float(row[f].iloc[0]),
            contribution=round(float(c), 4),
            direction="increases_risk" if c > 0 else "decreases_risk",
        )
        for f, c in zip(features, sv)
    ]
    contributions.sort(key=lambda c: -abs(c.contribution))
    top_contribs = contributions[:3]
    top_signals = [c.feature for c in top_contribs]
    reason_codes = []
    top_features = set(top_signals)
    if {"new_device_flag", "new_geo_flag"}.issubset(top_features) or (txn.new_device_flag and txn.new_geo_flag):
        reason_codes.append("NEW_DEVICE_NEW_LOCATION")
    if txn.amount_dev_from_avg >= 2 or "amount_dev_from_avg" in top_features:
        reason_codes.append("SPEND_ANOMALY")
    if txn.cvv_retry_count >= 2 or "cvv_retry_count" in top_features:
        reason_codes.append("CARD_TESTING_PATTERN")
    if txn.velocity_1h >= 4 or "velocity_1h" in top_features:
        reason_codes.append("VELOCITY_SPIKE")
    if txn.ip_billing_mismatch and "IP_BILLING_MISMATCH" not in reason_codes:
        reason_codes.append("IP_BILLING_MISMATCH")

    explanation = (
        f"Scored {proba:.2%} fraud probability (operating threshold {threshold:.2%}). "
        f"Decision '{decision}' driven primarily by: "
        + ", ".join(f"{c.feature} ({c.direction.replace('_', ' ')})" for c in top_contribs) + "."
    )

    result = RiskDecision(
        txn_id=txn.txn_id,
        fraud_probability=round(proba, 4),
        decision=decision,
        threshold_used=round(threshold, 4),
        top_risk_signals=top_signals,
        explanation=explanation,
        signal_contributions=contributions,
        reason_codes=reason_codes[:4],
    )
    if decision == "review":
        create_case(txn.txn_id, result)
    return result


def _score_records():
    if not AUDIT_LOG_PATH.exists():
        return []
    return [json.loads(line) for line in AUDIT_LOG_PATH.read_text().splitlines() if line.strip()]


def _transaction_for(txn_id):
    for record in reversed(_score_records()):
        if record.get("txn_id") == txn_id and record.get("input"):
            return TransactionIn(**record["input"])
    return None


def _decision_for_probability(probability, threshold):
    if probability >= threshold + REVIEW_BAND:
        return "block"
    if probability >= threshold:
        return "review"
    return "allow"


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/metrics")
def metrics():
    if not METRICS_PATH.exists():
        raise HTTPException(500, "No metrics yet — run `python -m app.model` first.")
    return json.loads(METRICS_PATH.read_text())


@app.post("/score", response_model=RiskDecision)
def score_transaction(txn: TransactionIn):
    result = score_row(txn)

    log_decision({
        "event_id": str(uuid.uuid4()),
        "type": "score",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "txn_id": txn.txn_id,
        "input": txn.model_dump(),
        "output": result.model_dump(),
    })

    return result


@app.post("/score/batch", response_model=BatchScoreResponse)
def score_batch(req: BatchScoreRequest):
    if len(req.transactions) > 2000:
        raise HTTPException(400, "Batch limited to 2000 transactions per request.")

    results = [score_row(t) for t in req.transactions]

    for txn, result in zip(req.transactions, results):
        log_decision({
            "event_id": str(uuid.uuid4()),
            "type": "score_batch",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "txn_id": txn.txn_id,
            "input": txn.model_dump(),
            "output": result.model_dump(),
        })

    counts = {"allow": 0, "review": 0, "block": 0}
    for r in results:
        counts[r.decision] += 1

    summary = {
        "total": len(results),
        "allow": counts["allow"],
        "review": counts["review"],
        "block": counts["block"],
        "avg_fraud_probability": round(sum(r.fraud_probability for r in results) / len(results), 4) if results else 0,
    }

    return BatchScoreResponse(results=results, summary=summary)


@app.get("/simulate/next")
def simulate_next():
    """Generates one realistic synthetic transaction and scores it — powers
    the dashboard's live demo feed so a pitch video shows the system
    reacting to a stream, not a single hand-typed example."""
    raw = random_transaction()
    ground_truth = raw.pop("_ground_truth_is_fraud")
    txn = TransactionIn(**raw)
    result = score_row(txn)

    log_decision({
        "event_id": str(uuid.uuid4()),
        "type": "score",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "txn_id": txn.txn_id,
        "input": txn.model_dump(),
        "output": result.model_dump(),
    })

    return {"transaction": txn.model_dump(), "result": result.model_dump(), "simulated_ground_truth_is_fraud": ground_truth}


@app.get("/threshold-curve")
def threshold_curve():
    if not METRICS_PATH.exists():
        raise HTTPException(500, "No metrics yet — run `python -m app.model` first.")
    m = json.loads(METRICS_PATH.read_text())
    return {
        "sweep": m.get("threshold_sweep", []),
        "current_threshold": m.get("operating_threshold"),
    }


@app.get("/baseline-comparison")
def baseline_comparison():
    if not METRICS_PATH.exists():
        raise HTTPException(500, "No metrics yet — run `python -m app.model` first.")
    m = json.loads(METRICS_PATH.read_text())
    return {
        "baseline": m.get("baseline_comparison", {}),
        "model": {"precision": m["precision"], "recall": m["recall"], "f1": m["f1"]},
    }


@app.post("/evidence", response_model=EvidencePacket)
def generate_evidence(req: EvidenceRequest):
    # Pull the transaction's real fraud probability from the audit log if
    # it was scored earlier in this session; only fall back to a neutral
    # placeholder if we genuinely have no record of it.
    proba = 0.0
    if AUDIT_LOG_PATH.exists():
        for line in reversed(AUDIT_LOG_PATH.read_text().strip().splitlines()):
            rec = json.loads(line)
            if rec["type"] == "score" and rec["txn_id"] == req.txn_id:
                proba = rec["output"]["fraud_probability"]
                break

    packet = build_evidence_packet(req, proba)

    log_decision({
        "event_id": str(uuid.uuid4()),
        "type": "evidence",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "txn_id": req.txn_id,
        "input": req.model_dump(),
        "output": packet.model_dump(),
    })

    return packet


@app.get("/cases")
def cases(status: str | None = None):
    return [case.model_dump() for case in list_cases(status)]


@app.get("/cases/{case_id}")
def case_detail(case_id: str):
    case = get_case(case_id)
    if not case:
        raise HTTPException(404, "Case not found")
    transaction = _transaction_for(case.txn_id)
    score = None
    evidence = None
    for record in reversed(_score_records()):
        if record.get("txn_id") != case.txn_id:
            continue
        if record.get("type") in ("score", "score_batch") and score is None:
            score = record.get("output")
        if record.get("type") == "evidence" and evidence is None:
            evidence = record.get("output")
    return {"case": case.model_dump(), "transaction": transaction.model_dump() if transaction else None,
            "score": score, "linked_evidence": evidence}


@app.post("/cases/{case_id}/resolve")
def resolve_case_endpoint(case_id: str, req: CaseResolution):
    if req.action not in ("approve", "override_allow", "override_block"):
        raise HTTPException(400, "action must be approve, override_allow, or override_block")
    case = get_case(case_id)
    if not case:
        raise HTTPException(404, "Case not found")
    resolved = resolve_case(case, req.action, req.note)
    log_decision({"event_id": str(uuid.uuid4()), "type": "case_resolution",
                  "timestamp": datetime.now(timezone.utc).isoformat(), "txn_id": case.txn_id,
                  "input": req.model_dump(), "output": resolved.model_dump()})
    return resolved


@app.post("/score/counterfactual", response_model=list[Counterfactual])
def counterfactual(req: CounterfactualRequest):
    txn = req.transaction or (_transaction_for(req.txn_id) if req.txn_id else None)
    if not txn:
        raise HTTPException(404, "Provide a transaction or a txn_id already present in the audit log")
    bundle = get_model()
    features, threshold = bundle["features"], bundle["threshold"]
    current = score_row(txn)
    candidates = []
    for feature in features:
        value = getattr(txn, feature)
        if feature in ("new_device_flag", "new_geo_flag", "ip_billing_mismatch"):
            values = [0, 1]
        else:
            maximum = max(float(value) * 2 + 2, 10.0)
            values = np.linspace(0, maximum, 41).tolist()
        best = None
        for candidate in values:
            if candidate == value:
                continue
            changed = txn.model_copy(update={feature: int(candidate) if feature in ("velocity_1h", "txn_hour", "merchant_risk_tier", "cvv_retry_count") else candidate})
            probability = float(bundle["model"].predict_proba(pd.DataFrame([changed.model_dump()])[features])[:, 1][0])
            decision = _decision_for_probability(probability, threshold)
            if decision != current.decision:
                distance = abs(float(candidate) - float(value))
                if best is None or distance < best[0]:
                    best = (distance, float(candidate), decision)
        if best:
            candidates.append(Counterfactual(feature=feature, current_value=float(value),
                                               needed_value=best[1], would_flip_to=best[2]))
    return sorted(candidates, key=lambda item: abs(item.needed_value - item.current_value))[:5]


@app.get("/evidence/{txn_id}/pdf")
def evidence_pdf(txn_id: str):
    packet = next((r.get("output") for r in reversed(_score_records())
                   if r.get("type") == "evidence" and r.get("txn_id") == txn_id), None)
    if not packet:
        raise HTTPException(404, "No evidence packet found for this transaction")
    try:
        from reportlab.lib.pagesizes import letter
        from reportlab.pdfgen import canvas
    except ImportError:
        raise HTTPException(500, "PDF export requires reportlab")
    stream = io.BytesIO()
    pdf = canvas.Canvas(stream, pagesize=letter)
    y = 750
    pdf.setFont("Helvetica-Bold", 16)
    pdf.drawString(54, y, "ChargeShield Evidence Packet")
    y -= 32
    pdf.setFont("Helvetica", 10)
    for label, value in (("Transaction", packet["txn_id"]), ("Recommendation", packet["recommended_response"]),
                         ("Confidence", str(packet["confidence"])), ("Generated", packet["generated_at"])):
        pdf.drawString(54, y, f"{label}: {value}")
        y -= 18
    y -= 10
    pdf.setFont("Helvetica-Bold", 11)
    pdf.drawString(54, y, "Summary")
    y -= 18
    pdf.setFont("Helvetica", 10)
    for text in [packet["evidence_summary"], "", "Evidence items:"] + [f"- {item}" for item in packet["evidence_items"]]:
        for line in [text[i:i + 95] for i in range(0, len(text), 95)] or [""]:
            pdf.drawString(54, y, line)
            y -= 15
            if y < 54:
                pdf.showPage(); y = 750
    pdf.save(); stream.seek(0)
    return StreamingResponse(stream, media_type="application/pdf",
                             headers={"Content-Disposition": f"attachment; filename={txn_id}-evidence.pdf"})


@app.get("/audit-log")
def audit_log(limit: int = 50, type: str | None = None, decision: str | None = None,
              since: str | None = None, until: str | None = None):
    if not AUDIT_LOG_PATH.exists():
        return []
    records = _score_records()
    def matches(record):
        output = record.get("output", {})
        timestamp = record.get("timestamp", "")
        return ((not type or record.get("type") == type) and
                (not decision or output.get("decision") == decision) and
                (not since or timestamp >= since) and (not until or timestamp <= until))
    return [record for record in records if matches(record)][-limit:]


# Serve the dashboard at /
dashboard_dir = BASE_DIR / "dashboard"
if dashboard_dir.exists():
    app.mount("/", StaticFiles(directory=str(dashboard_dir), html=True), name="dashboard")
