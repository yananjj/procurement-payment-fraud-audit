# Methodology

## Objective

The objective is to build a narrow, reproducible prototype for identifying high-risk procurement payment records. The prototype compares a simple baseline against an improved model that uses procurement-specific feature engineering.

## Data design

The project uses synthetic transaction-level payment data. Each record represents one procurement payment and includes:

- agency identifier
- vendor identifier
- procurement type
- spending category
- contract value
- invoice amount
- timing indicators
- prior vendor activity
- amendment count
- number of competitive bids
- delivery delay
- simulated fraud-risk label

The label is generated from a latent risk function. Higher risk is assigned to combinations of signals that are plausible audit concerns, such as:

- single-source or emergency procurement
- low number of competitive bids
- invoice values close to approval thresholds
- repeated contract amendments
- late delivery
- unusually rounded or high invoice amounts

The label is not a real fraud label. It only supports controlled experimentation.

## Baseline method

The baseline is a class-weighted logistic regression model trained on raw transaction fields. It provides a transparent reference point and helps show whether a more flexible model adds value.

## Improved method

The improved method is a class-weighted random forest trained on both raw fields and engineered features. The engineered features are designed to represent procurement audit reasoning in a simple way:

- `invoice_to_contract_ratio`
- `near_approval_threshold`
- `low_competition`
- `high_amendment_count`
- `late_delivery_flag`
- `log_invoice_amount`

Random forest is used because it can model nonlinear combinations of risk indicators while remaining lightweight and easy to run locally.

## Evaluation metrics

The experiment reports:

- precision: share of flagged records that are truly labeled high-risk
- recall: share of high-risk records successfully flagged
- F1 score: balance between precision and recall
- ROC-AUC: ranking quality across thresholds
- PR-AUC: useful for imbalanced risk-screening settings
- confusion-matrix counts: true negatives, false positives, false negatives, true positives

In fraud-risk screening, recall and PR-AUC are often especially informative because high-risk cases may be relatively rare. Precision is also important because false positives can create unnecessary audit workload.

## Reproducibility

The experiment uses fixed random seeds. Running:

```bash
python experiments/run_experiment.py
```

will regenerate the synthetic dataset, retrain both models, evaluate them, and save outputs.

## Interpretation

The results should be interpreted as evidence that the implementation pipeline works, not as evidence that the model can detect real fraud. The synthetic setup is useful for demonstrating methodology, code structure, evaluation logic, and domain-specific feature design.
