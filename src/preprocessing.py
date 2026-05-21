"""Preprocessing utilities for procurement payment fraud-risk modeling."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler


TARGET = "fraud_risk_label"
ID_COLUMNS = ["payment_id"]
CATEGORICAL_COLUMNS = ["agency_id", "vendor_id", "procurement_type", "category"]
NUMERIC_COLUMNS = [
    "contract_value",
    "invoice_amount",
    "days_between_award_and_invoice",
    "invoice_delay_days",
    "prior_vendor_contracts",
    "amendment_count",
    "competitive_bids",
    "delivery_delay_days",
]


@dataclass
class SplitData:
    """Container for train/test splits."""

    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add interpretable procurement-payment risk features.

    Features are intentionally simple so the prototype remains explainable.
    """
    out = df.copy()
    out["invoice_to_contract_ratio"] = out["invoice_amount"] / out["contract_value"].clip(lower=1)
    out["near_approval_threshold"] = (
        out["invoice_amount"].mod(10000).between(9400, 9999)
        | out["invoice_amount"].mod(25000).between(23500, 24999)
        | out["invoice_amount"].mod(50000).between(47000, 49999)
    ).astype(int)
    out["low_competition"] = (out["competitive_bids"] <= 2).astype(int)
    out["high_amendment_count"] = (out["amendment_count"] >= 2).astype(int)
    out["late_delivery_flag"] = (out["delivery_delay_days"] > 14).astype(int)
    out["log_invoice_amount"] = np.log1p(out["invoice_amount"])
    return out


def split_features_target(
    df: pd.DataFrame,
    use_engineered_features: bool,
    test_size: float = 0.25,
    random_state: int = 42,
) -> SplitData:
    """Split data into reproducible train/test partitions."""
    data = add_engineered_features(df) if use_engineered_features else df.copy()
    X = data.drop(columns=[TARGET] + [col for col in ID_COLUMNS if col in data.columns])
    y = data[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
    return SplitData(X_train=X_train, X_test=X_test, y_train=y_train, y_test=y_test)


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Build a sklearn preprocessor for numeric and categorical fields."""
    categorical = [col for col in CATEGORICAL_COLUMNS if col in X.columns]
    numeric = [col for col in X.columns if col not in categorical]

    return ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), numeric),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical),
        ]
    )
