# Credit Risk Model

An original credit-default risk model built with Python and scikit-learn, evaluated the way a lender would evaluate it: discrimination (AUC, Gini, KS), decision quality at a threshold (precision, recall), probability calibration, and fairness slices.

**Data:** fully synthetic (20,000 generated applicants, seed 42). No real customer data is used anywhere in this repository. The data-generating process is documented in `src/credit_risk.py`, so every result is reproducible and the limits below are honest.

## Results (held-out test set, 5,000 applicants, default rate 36.0%)

| Model | AUC | Gini | KS | Precision | Recall | Brier |
|---|---|---|---|---|---|---|
| Logistic regression (Platt-calibrated) | 0.767 | 0.534 | 0.397 | 0.672 | 0.468 | 0.182 |
| Hist gradient boosting (Platt-calibrated) | 0.765 | 0.529 | 0.392 | 0.668 | 0.462 | 0.184 |

Threshold 0.5. Full metrics, calibration tables and fairness slices: `outputs/metrics.json`.

## What the numbers mean

- **Discrimination is moderate, not magical.** AUC 0.767 on synthetic data with irreducible noise is a realistic credit-scoring result, not a leaderboard number. The simpler logistic model matches gradient boosting here because the synthetic risk function is mostly additive — a useful lesson: model complexity must earn its place.
- **Calibration is close.** Predicted vs observed default rates track within about 1–2 percentage points across deciles for logistic regression, which matters when probabilities feed pricing or provisioning.
- **Recall at 0.5 is 0.47.** More than half of defaults are missed at this threshold. A real lender would choose the threshold from loss economics (cost of a missed default vs cost of a declined good applicant), not from a default 0.5.

## Fairness check

A protected `group` attribute (A/B) is generated but **never used as a feature**; it exists only for slice evaluation. On the test set, AUC by group is 0.763 (A) vs 0.773 (B) for logistic regression, and the approval-rate ratio (B/A) is 1.004. On synthetic data this mainly proves the measurement plumbing works — it is not evidence about any real population.

## Features

Age, income, employment years, debt-to-income ratio, credit utilisation, missed payments (12 months), existing loans, loan amount, loan term, savings. Train/test split is stratified 75/25; calibration uses 5-fold cross-validation on the training set only, so test metrics are untouched by fitting.

## Run it

```bash
pip install -r requirements.txt
python src/credit_risk.py      # trains both models, writes outputs/metrics.json
python -m pytest tests -q      # 4 tests
```

## Limits

- Synthetic data: relationships are assumed, not learned from a real portfolio. Do not use for lending decisions.
- No reject-inference, no macroeconomic variables, no bureau data, no time-based validation split — all required before any real deployment.
- Fairness slices cover one binary attribute with a small built-in outcome offset; real fairness work needs legal review and richer attributes handled under applicable regulation.

## Author

Nitin Sethi — part of an original, test-backed ML project series on GitHub (github.com/MeNitinsethi). Educational project; not financial advice.
