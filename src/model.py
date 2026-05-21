"""Improved model for procurement payment fraud-risk scoring."""

from __future__ import annotations

from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from src.preprocessing import build_preprocessor


def build_improved_model(X_train, random_state: int = 42):
    """Create an improved model with engineered features and class weighting.

    Random forest is chosen because it can capture nonlinear interactions among
    procurement signals while remaining lightweight enough for laptop execution.
    """
    preprocessor = build_preprocessor(X_train)
    model = RandomForestClassifier(
        n_estimators=160,
        max_depth=9,
        min_samples_leaf=8,
        class_weight="balanced_subsample",
        random_state=random_state,
        n_jobs=-1,
    )
    return Pipeline(steps=[("preprocessor", preprocessor), ("classifier", model)])
