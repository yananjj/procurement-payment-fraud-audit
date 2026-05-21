# Research Positioning

## Relationship to the person's field

This project connects AI-based financial fraud detection with digital government, public procurement, and supply-chain oversight. Procurement payment data sits at the intersection of public finance, supplier management, and administrative decision systems. A focused prototype in this area demonstrates how domain knowledge can be translated into reproducible analytics code.

The project is intentionally narrow. Instead of attempting to build a broad anti-fraud platform, it studies one specific task: risk classification for procurement payment records. This scope is suitable for a research prototype because it allows the problem, assumptions, methods, and evaluation metrics to remain clear.

## Practical relevance of the problem

Public procurement systems generate structured data about contracts, vendors, invoices, delivery timing, amendments, and payment amounts. These records can contain signals that are relevant for audit triage. For example, payments close to approval thresholds, repeated amendments, limited competition, or delayed delivery may deserve additional review.

A technical prototype can show how such signals may be operationalized in a responsible way. It can also clarify the difference between risk screening and proof of misconduct. This distinction is important in digital government because automated systems should support human review rather than replace institutional judgment.

## Demonstration of technical implementation ability

The repository demonstrates technical implementation ability through:

- modular Python source code
- synthetic data generation with reproducible seeds
- domain-informed feature engineering
- baseline and improved machine learning models
- evaluation with multiple metrics
- saved experiment outputs
- documentation of methodology, limitations, and future work
- basic tests for data generation, preprocessing, and model fitting

The prototype also shows an applied research mindset. It does not rely on heavy deep learning frameworks or exaggerated claims. Instead, it emphasizes a clear research question, transparent assumptions, reproducible experimentation, and careful interpretation.

## Appropriate use

This project is best understood as a compact applied analytics demonstration for research and portfolio purposes. It can support discussion of AI in public-sector financial integrity, procurement analytics, audit prioritization, and responsible use of predictive models.

It should not be interpreted as a validated fraud detection tool. Any real-world use would require legal review, data governance, stakeholder consultation, audit validation, and safeguards against unfair or unsupported decisions.
