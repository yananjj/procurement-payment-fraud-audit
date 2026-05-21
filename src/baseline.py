"""Baseline model for fraud-risk classification."""

from __future__ import annotations

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.preprocessing import build_preprocessor


def build_baseline_model(X_train):
    """Create a logistic-regression baseline using raw transaction fields."""
    preprocessor = build_preprocessor(X_train)
    model = LogisticRegression(max_iter=1000, class_weight="balanced", solver="liblinear")
    return Pipeline(steps=[("preprocessor", preprocessor), ("classifier", model)])
