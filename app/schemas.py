from typing import Optional

from pydantic import BaseModel, Field


class TransactionIn(BaseModel):
    txn_id: str = Field(..., examples=["txn_000123"])
    amount_inr: float
    velocity_1h: int = Field(..., description="Transactions from same card/device in the last hour")
    amount_dev_from_avg: float = Field(..., description="Standard deviations from customer's historical average spend")
    new_device_flag: int = Field(..., ge=0, le=1)
    new_geo_flag: int = Field(..., ge=0, le=1)
    txn_hour: int = Field(..., ge=0, le=23)
    merchant_risk_tier: int = Field(..., ge=1, le=3)
    ip_billing_mismatch: int = Field(..., ge=0, le=1)
    cvv_retry_count: int = Field(..., ge=0)


class SignalContribution(BaseModel):
    feature: str
    value: float
    contribution: float  # SHAP value: positive pushes toward fraud, negative toward legit
    direction: str  # "increases_risk" | "decreases_risk"


class RiskDecision(BaseModel):
    txn_id: str
    fraud_probability: float
    decision: str  # "allow" | "review" | "block"
    threshold_used: float
    top_risk_signals: list[str]
    explanation: str
    signal_contributions: list[SignalContribution] = []
    reason_codes: list[str] = []


class Case(BaseModel):
    case_id: str
    txn_id: str
    status: str
    fraud_probability: Optional[float] = None
    analyst_note: str = ""
    created_at: str
    resolved_at: str | None = None


class CaseResolution(BaseModel):
    action: str
    note: str = ""


class CounterfactualRequest(BaseModel):
    txn_id: str | None = None
    transaction: TransactionIn | None = None


class Counterfactual(BaseModel):
    feature: str
    current_value: float
    needed_value: float
    would_flip_to: str


class BatchScoreRequest(BaseModel):
    transactions: list[TransactionIn]


class BatchScoreResponse(BaseModel):
    results: list[RiskDecision]
    summary: dict


class EvidenceRequest(BaseModel):
    txn_id: str
    customer_name: str
    order_id: str
    delivery_confirmed: bool = False
    delivery_proof_url: str | None = None
    customer_ip_country: str | None = None
    billing_country: str | None = None
    dispute_deadline: str | None = None


class EvidencePacket(BaseModel):
    txn_id: str
    generated_at: str
    recommended_response: str  # "accept_liability" | "dispute"
    evidence_summary: str
    evidence_items: list[str]
    confidence: float
