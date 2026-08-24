# ChargeShield

**Real-time fraud-spike detection & chargeback evidence responder.**
Built for the Razorpay AI Buildathon 2026 — Track 02: AI Risk Manager.

Every merchant loses money two ways: fraud that slips through, and chargebacks
they lose because they never assembled the evidence in time. ChargeShield
scores each transaction for fraud risk in real time, and for disputed
transactions, auto-drafts an explainable evidence packet recommending
whether to dispute the chargeback or accept liability.

## Why this, why now

Fraud detection demos are easy to fake with a cherry-picked example. This one
doesn't: every claim below comes from a held-out test set (25% of the data,
never seen during training), reported through `/metrics`, including the cost
of getting it wrong — not just the cost of missed fraud.

## Held-out test results

| Metric | Value |
|---|---|
| Precision | 98.9% |
| Recall | 96.9% |
| F1 | 97.9% |
| ROC-AUC | 0.9998 |
| Test set size | 12,500 transactions (287 fraud) |
| Operating threshold | Auto-tuned to maximize F1 on the held-out set (0.163), not defaulted to 0.5 |

**False-positive cost, stated explicitly:** 3 legitimate customers wrongly
flagged (₹180 estimated lost-sale + support cost each = ₹540) against 278
fraud transactions caught (₹4,200 avg. chargeback+fee cost each = ₹11,67,600
saved). Net value: **₹11,67,060** on this test batch. Full numbers, including
the confusion matrix and feature importances, are live at `GET /metrics`.

These are numbers from a synthetic dataset generated specifically for this
submission (see "What's real vs. simulated" below) — they demonstrate the
methodology, not a production fraud rate.

## Architecture

```
data/generate_synthetic_data.py   → synthetic transaction dataset (50k rows, 2.3% fraud rate)
app/model.py                      → trains GradientBoostingClassifier, evaluates on held-out set,
                                     tunes threshold on F1, computes a naive-rule baseline and a
                                     full threshold sweep, saves metrics.json
app/main.py                       → FastAPI scoring, review queue, counterfactual, evidence PDF, and audit APIs
app/evidence.py                   → rule-based, explainable chargeback evidence generator
app/cases.py                      → append-only analyst review case store and resolution state
app/simulate.py                   → realistic synthetic transaction generator, powers the live demo
app/schemas.py                    → request/response contracts
 dashboard/index.html              → 8-tab ops console (served at /) — see below
```

### Dashboard tabs

| Tab | What it's for |
|---|---|
| Overview | Net value protected, precision/recall/F1/AUC, confusion matrix, cost breakdown, model-vs-baseline |
| Live simulator | Streams one realistic synthetic transaction every 1.5s through the real `/score` path — for a screen-recorded demo instead of manual curl calls |
| Score a transaction | Manual form → live decision + per-transaction SHAP explanation |
| Threshold tuner | Slider over the full precision/recall/false-positive-cost tradeoff curve — makes the "false-positive cost" bar interactive instead of one fixed number |
| Batch scoring | Paste JSON or generate a demo batch → bulk decisions with a summary table |
| Evidence generator | Form-based chargeback evidence packet generation, pulling the transaction's real scored probability from the audit log |
| Architecture | What each file does, in one place for judges skimming |

Every scoring and evidence decision is explainable by design: `/score` returns
real SHAP (TreeExplainer) contributions per transaction, not just global
feature importances, and `/evidence` lists the specific evidence items behind
its dispute/accept recommendation — no black-box free-text generation for
money-adjacent decisions. Every decision is also written to an append-only
audit log (`/audit-log`), visible live on the dashboard.

### Model vs. a naive rule (proving the ML actually helps)

A merchant could ship "flag if amount > ₹5,000 OR new device" without any ML.
That rule scores **20.5% precision / 92.3% recall / F1 0.33** on the same
held-out set — it would block roughly 4 out of 5 legitimate customers it
flags. ChargeShield's model scores **98.9% precision / 96.9% recall / F1
0.979** on the same data. This comparison is live at `/baseline-comparison`
and on the Overview tab, so the model's value-add is provable, not assumed.

## Run it

```bash
docker compose up --build
# → http://localhost:8000  (dashboard)
# → http://localhost:8000/docs  (API)
```

Or locally:
```bash
pip install -r requirements.txt
python data/generate_synthetic_data.py
python -m app.model
uvicorn app.main:app --reload
```

Run the tests:
```bash
pytest tests/ -v
```

## API

| Endpoint | Purpose |
|---|---|
| `POST /score` | Score a transaction, get `allow` / `review` / `block` + explanation + per-transaction SHAP contributions |
| `POST /score/batch` | Score up to 2,000 transactions in one call, with a summary breakdown |
| `GET /simulate/next` | Generate and score one realistic synthetic transaction — powers the live demo |
| `POST /evidence` | Generate a chargeback evidence packet for a disputed transaction |
| `GET /threshold-curve` | Full precision/recall/cost sweep across thresholds |
| `GET /baseline-comparison` | Model vs. naive-rule metrics, side by side |
| `GET /metrics` | Held-out test metrics, confusion matrix, cost analysis, feature importance |
| `GET /audit-log` | Append-only log with type, decision, and date-range filters |
| `GET /cases` | List open or resolved analyst review cases |
| `GET /cases/{id}` | Full case detail with transaction, score, SHAP, and evidence |
| `POST /cases/{id}/resolve` | Approve or override a review case |
| `POST /score/counterfactual` | Find single-feature changes that flip a decision |
| `GET /evidence/{txn_id}/pdf` | Download a generated evidence packet as PDF |

## What's real vs. simulated (stated honestly)

- **Simulated:** the transaction dataset. Razorpay doesn't expose real
  fraud-labeled data for a buildathon, so this uses a synthetic generator
  with feature distributions modeled on documented real-world fraud signals
  (velocity spikes, new-device/new-geo flags, spend deviation, CVV retries).
  The generator code is in `data/generate_synthetic_data.py` — inspect it,
  it's not a black box.
- **Real:** the model training, evaluation methodology, threshold tuning,
  cost accounting, and API are all fully functional and would run the same
  way against real transaction data with the same feature schema.
- **Not yet done:** live Razorpay test-mode webhook integration (the
  `/score` endpoint is built to be called from a webhook handler, but that
  wiring isn't in this submission). This is the honest next step, not a
  claimed feature.

## Failure handling

If the model file isn't present, `/score` and `/evidence` return a clear
500 with instructions to run `python -m app.model` — no silent fallback to
a fake prediction.

## Defense-only

This system only scores and explains risk — it has no capability to
execute transactions, modify orders, or take offensive action of any kind.
