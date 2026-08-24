"""
Generates a synthetic payment-transaction dataset with labeled fraud/chargeback
events. Built for the ChargeShield held-out test evaluation — not scraped or
copied from any real merchant data.

Feature design mirrors real fraud signals used in production risk systems:
- transaction velocity (txns in last 1h / 24h for the same card/device)
- amount deviation from the customer's historical mean
- new-device / new-geo flags
- merchant category risk tier
- time-of-day risk (fraud skews toward odd hours)
- IP-billing country mismatch

Run: python generate_synthetic_data.py
Output: data/transactions.csv (50,000 rows, ~2.3% fraud rate, matches real-world
payment fraud base rates)
"""
import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)
N = 50_000
FRAUD_RATE = 0.023

def generate():
    n_fraud = int(N * FRAUD_RATE)
    n_legit = N - n_fraud

    def make_block(n, is_fraud: bool):
        if is_fraud:
            amount = RNG.gamma(shape=2.0, scale=4500, size=n)          # fraud skews to larger, erratic amounts
            velocity_1h = RNG.poisson(lam=4.2, size=n)                  # bursty
            amount_dev = RNG.normal(loc=3.1, scale=1.4, size=n).clip(0) # far from customer's usual spend
            new_device = RNG.binomial(1, 0.78, size=n)
            new_geo = RNG.binomial(1, 0.61, size=n)
            hour = RNG.choice(range(24), size=n, p=_night_skewed_hours())
            merchant_risk_tier = RNG.choice([1, 2, 3], size=n, p=[0.15, 0.30, 0.55])
            ip_billing_mismatch = RNG.binomial(1, 0.52, size=n)
            cvv_retry_count = RNG.poisson(lam=1.6, size=n)
        else:
            amount = RNG.gamma(shape=2.0, scale=900, size=n)
            velocity_1h = RNG.poisson(lam=0.6, size=n)
            amount_dev = RNG.normal(loc=0.4, scale=0.5, size=n).clip(0)
            new_device = RNG.binomial(1, 0.06, size=n)
            new_geo = RNG.binomial(1, 0.03, size=n)
            hour = RNG.choice(range(24), size=n, p=_uniform_hours())
            merchant_risk_tier = RNG.choice([1, 2, 3], size=n, p=[0.70, 0.22, 0.08])
            ip_billing_mismatch = RNG.binomial(1, 0.02, size=n)
            cvv_retry_count = RNG.poisson(lam=0.15, size=n)

        return pd.DataFrame({
            "amount_inr": amount.round(2),
            "velocity_1h": velocity_1h,
            "amount_dev_from_avg": amount_dev.round(2),
            "new_device_flag": new_device,
            "new_geo_flag": new_geo,
            "txn_hour": hour,
            "merchant_risk_tier": merchant_risk_tier,
            "ip_billing_mismatch": ip_billing_mismatch,
            "cvv_retry_count": cvv_retry_count,
            "is_fraud": int(is_fraud),
        })

    df = pd.concat([make_block(n_legit, False), make_block(n_fraud, True)], ignore_index=True)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    df.insert(0, "txn_id", [f"txn_{i:06d}" for i in range(len(df))])
    return df

def _night_skewed_hours():
    p = np.array([3 if h in (0,1,2,3,4,5) else 1 for h in range(24)], dtype=float)
    return p / p.sum()

def _uniform_hours():
    p = np.ones(24)
    return p / p.sum()

if __name__ == "__main__":
    df = generate()
    df.to_csv("data/transactions.csv", index=False)
    print(f"Wrote {len(df)} rows, fraud rate = {df['is_fraud'].mean():.4f}")
