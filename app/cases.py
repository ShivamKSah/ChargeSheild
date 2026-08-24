import json
from datetime import datetime, timezone
from pathlib import Path

from app.schemas import Case


CASES_PATH = Path(__file__).resolve().parent.parent / "models" / "cases.jsonl"


def _now():
    return datetime.now(timezone.utc).isoformat()


def _events():
    if not CASES_PATH.exists():
        return []
    return [json.loads(line) for line in CASES_PATH.read_text().splitlines() if line.strip()]


def list_cases(status=None):
    latest = {}
    for event in _events():
        if "fraud_probability" not in event:
            event["fraud_probability"] = None
        latest[event["case_id"]] = event
    cases = [Case(**event) for event in latest.values()]
    if status:
        cases = [case for case in cases if case.status == status]
    return sorted(cases, key=lambda case: case.created_at, reverse=True)


def get_case(case_id):
    for case in list_cases():
        if case.case_id == case_id:
            return case
    return None


def create_case(txn_id, score):
    case = Case(
        case_id=f"case_{txn_id}_{int(datetime.now(timezone.utc).timestamp() * 1000)}",
        txn_id=txn_id,
        status="open",
        fraud_probability=score.fraud_probability,
        analyst_note="",
        created_at=_now(),
        resolved_at=None,
    )
    CASES_PATH.parent.mkdir(exist_ok=True)
    with CASES_PATH.open("a") as handle:
        handle.write(json.dumps(case.model_dump()) + "\n")
    return case


def resolve_case(case, action, note):
    status = {
        "approve": "approved",
        "override_allow": "overridden_allow",
        "override_block": "overridden_block",
    }[action]
    resolved = case.model_copy(update={
        "status": status,
        "analyst_note": note,
        "resolved_at": _now(),
    })
    with CASES_PATH.open("a") as handle:
        handle.write(json.dumps(resolved.model_dump()) + "\n")
    return resolved
