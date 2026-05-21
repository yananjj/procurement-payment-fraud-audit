# Procurement Payment Fraud Audit

## Project overview

This repository is a small research prototype for using AI methods to detect **fraud-risk patterns in public procurement payment transactions**. It focuses on a narrow task: classifying whether a synthetic procurement payment record should be flagged for further audit review.

The project uses only lightweight Python libraries and can run on a normal laptop within a few minutes. It includes a synthetic data generator, a baseline model, an improved model, evaluation metrics, visualization, documentation, and basic tests.

## Research problem

Public agencies often process many procurement payments across agencies, vendors, contract types, and approval thresholds. Some payment records may contain risk signals such as low competition, single-source procurement, repeated contract amendments, late delivery, or invoice amounts close to approval thresholds.

The narrow research question is:

> Can simple machine learning models improve the identification of high-risk procurement payment records compared with a basic logistic-regression baseline, using interpretable transaction-level indicators?

This is not a production fraud detection system. It is a reproducible applied analytics prototype for studying how procurement-payment risk indicators can be translated into a technical implementation.

## Why the topic matters

Financial fraud detection is important in digital government and public procurement because payment integrity affects budget discipline, supplier accountability, and public trust. A lightweight prototype can help demonstrate how audit-oriented data signals may be structured, modeled, and evaluated without claiming real-world enforcement capability.

## Repository structure

```text
procurement-payment-fraud-audit/
  README.md
  requirements.txt
  LICENSE
  .gitignore
  src/
    __init__.py
    data_generator.py
    preprocessing.py
    baseline.py
    model.py
    evaluation.py
    visualization.py
  experiments/
    run_experiment.py
  docs/
    methodology.md
    limitations.md
    research_positioning.md
  tests/
    test_basic.py
```

Generated folders after running the experiment:

```text
data/
  synthetic_payments.csv
outputs/
  metrics.csv
  metric_comparison.png
```

## Installation

Create and activate a virtual environment:

```bash
python -m venv .venv
```

On macOS or Linux:

```bash
source .venv/bin/activate
```

On Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Quick start

Run the full experiment:

```bash
python experiments/run_experiment.py
```

Run tests:

```bash
pytest
```

## Methodology summary

The prototype follows this workflow:

1. Generate synthetic procurement payment records.
2. Train a baseline logistic regression model using raw transaction fields.
3. Train an improved random forest model using engineered risk indicators.
4. Evaluate both models using precision, recall, F1, ROC-AUC, PR-AUC, and confusion-matrix counts.
5. Save results to `outputs/metrics.csv` and `outputs/metric_comparison.png`.

The improved model adds interpretable indicators such as:

- invoice-to-contract ratio
- invoice amount near approval thresholds
- low competition flag
- high amendment count flag
- late delivery flag
- log-transformed invoice amount

## Example output

A typical run prints a comparison table similar to:

```text
Model comparison:
                              model  precision  recall    f1  roc_auc  pr_auc  true_negatives  false_positives  false_negatives  true_positives
      Baseline: logistic regression      0.29    0.67  0.40     0.72    0.34             ...              ...              ...             ...
Improved: engineered random forest      0.33    0.61  0.43     0.76    0.40             ...              ...              ...             ...
```

Exact values may vary slightly by library version, but the random seed is fixed for reproducibility.

## Limitations

- The dataset is synthetic and does not represent real fraud cases.
- The target label is simulated from known risk factors, so performance does not prove real-world fraud detection ability.
- The prototype does not include human audit workflows, legal review, or deployment monitoring.
- The model should not be used to accuse vendors, agencies, or individuals of fraud.
- Fairness and governance issues are discussed conceptually but not fully implemented as compliance controls.

See `docs/limitations.md` for more detail.

## Future work

Future extensions could include:

- testing on public procurement open-data fields where legally and ethically appropriate
- adding temporal validation by fiscal quarter
- comparing additional interpretable models
- evaluating subgroup error rates across agency or procurement category
- adding explainability summaries for audit triage
- developing a human-in-the-loop review interface

## Disclaimer

This repository is a **research prototype**. It uses synthetic data and simplified modeling assumptions. It is designed to demonstrate technical implementation ability in AI-based financial fraud-risk analytics for procurement settings. It is not a production system and should not be used for real enforcement, vendor scoring, or automated audit decisions.
