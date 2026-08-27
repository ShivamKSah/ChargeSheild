$ErrorActionPreference = "Stop"
Add-Type -AssemblyName System.Speech

$output = Join-Path $PSScriptRoot "rendered\ChargeShield_voiceover.wav"
$text = @"
Every merchant has two versions of the same problem. Fraud that slips through costs money today. Chargebacks that arrive later cost even more when the evidence is scattered or late. ChargeShield is built for the moment between a transaction and a loss: score the risk, explain the decision, and give an analyst a clear next action.

Most fraud demos show one suspicious transaction and call it intelligence. Real risk operations are different. Teams need a calibrated decision for every payment, a reason they can defend, a queue for the cases that need judgment, and evidence when a customer disputes a charge. They also need to know the cost of false positives. Blocking a good customer is not free. ChargeShield makes those tradeoffs visible instead of hiding them behind a single accuracy number.

ChargeShield is a FastAPI risk operations console. A transaction enters the same scoring path whether it comes from the manual form, the batch endpoint, or the live simulator. The model returns allow, review, or block. Each result includes fraud probability, the operating threshold, reason codes, and per-transaction SHAP contributions. Review decisions automatically create analyst cases. Analysts can inspect the original transaction, review the explanation, generate chargeback evidence, and resolve or override the case. Every important decision is appended to the audit log.

This is not a cherry-picked metric. The model is evaluated on a held-out test set of twelve thousand five hundred synthetic transactions, including two hundred eighty-seven fraud cases. ChargeShield reaches ninety-eight point nine percent precision, ninety-six point nine percent recall, and a ninety-seven point nine percent F1 score, with a ROC-AUC of zero point nine nine nine eight. The operating threshold is tuned for F1 rather than copied from a default. The dashboard also compares the model against a naive high-amount-or-new-device rule, and exposes the full threshold and cost curve. That means a reviewer can see both performance and the business tradeoff.

First, the Overview tab shows the protected value, the confusion matrix, the cost breakdown, and the model-versus-baseline comparison. Next, Live Simulator streams realistic synthetic transactions through the real score path. A normal purchase can be allowed, an unusual spend pattern can enter review, and a concentrated combination of new device, new location, velocity, or CVV retries can be blocked. In Score a Transaction, an analyst can submit a payment and immediately see the probability and the three strongest signals. In Evidence Generator, a disputed transaction becomes a structured packet with the scored probability and supporting evidence. Finally, Cases turns the review queue into an accountable workflow: approve, override, and audit the resolution.

ChargeShield is a working risk decision layer, not a static mockup. Its architecture is intentionally practical: a model, an explainable scoring API, an analyst queue, an evidence generator, and a dashboard that makes the economics inspectable. The next step is connecting the score endpoint to a payment provider's test-mode webhook and replacing the synthetic training set with governed labeled data. The foundation is ready. ChargeShield helps merchants lose less money, make fewer blind decisions, and respond to chargebacks with evidence instead of guesswork.
"@

New-Item -ItemType Directory -Force (Split-Path $output) | Out-Null
$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer
$synth.Rate = -2
$synth.Volume = 100
$synth.SetOutputToWaveFile($output)
$synth.Speak($text)
$synth.Dispose()
Write-Output $output