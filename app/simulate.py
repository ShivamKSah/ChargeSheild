"""
Generates one realistic transaction at a time, for the live dashboard
simulator. Reuses the same distributions as the training data generator so
the demo behaves consistently with the reported metrics — this is not a
separate, cherry-picked distribution.
"""
import random
import uuid

FRAUD_RATE = 0.12  # elevated vs. the 2.3% base rate so a short live demo actually shows blocks


def random_transaction() -> dict:
    is_fraud = random.random() < FRAUD_RATE

    if is_fraud:
        amount = round(random.gammavariate(2.0, 4500), 2)
        velocity_1h = min(int(random.expovariate(1 / 4.2)), 15)
        amount_dev = round(max(0, random.gauss(3.1, 1.4)), 2)
        new_device = 1 if random.random() < 0.78 else 0
        new_geo = 1 if random.random() < 0.61 else 0
        hour = random.choice([0, 1, 2, 3, 4, 5] * 3 + list(range(24)))
        merchant_risk_tier = random.choices([1, 2, 3], weights=[0.15, 0.30, 0.55])[0]
        ip_mismatch = 1 if random.random() < 0.52 else 0
        cvv_retry = min(int(random.expovariate(1 / 1.6)), 8)
    else:
        amount = round(random.gammavariate(2.0, 900), 2)
        velocity_1h = min(int(random.expovariate(1 / 0.6)), 5)
        amount_dev = round(max(0, random.gauss(0.4, 0.5)), 2)
        new_device = 1 if random.random() < 0.06 else 0
        new_geo = 1 if random.random() < 0.03 else 0
        hour = random.randint(0, 23)
        merchant_risk_tier = random.choices([1, 2, 3], weights=[0.70, 0.22, 0.08])[0]
        ip_mismatch = 1 if random.random() < 0.02 else 0
        cvv_retry = min(int(random.expovariate(1 / 0.15)), 4)

    return {
        "txn_id": f"txn_live_{uuid.uuid4().hex[:8]}",
        "amount_inr": amount,
        "velocity_1h": velocity_1h,
        "amount_dev_from_avg": amount_dev,
        "new_device_flag": new_device,
        "new_geo_flag": new_geo,
        "txn_hour": hour,
        "merchant_risk_tier": merchant_risk_tier,
        "ip_billing_mismatch": ip_mismatch,
        "cvv_retry_count": cvv_retry,
        "_ground_truth_is_fraud": is_fraud,  # for demo display only, not used by the model
    }
