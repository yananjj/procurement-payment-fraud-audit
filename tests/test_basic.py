"""Basic tests for the research prototype."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_generator import generate_procurement_payments
from src.preprocessing import add_engineered_features, split_features_target
from src.baseline import build_baseline_model


def test_data_generator_shape_and_target():
    df = generate_procurement_payments(n_samples=200, random_state=7)
    assert df.shape[0] == 200
    assert "fraud_risk_label" in df.columns
    assert set(df["fraud_risk_label"].unique()).issubset({0, 1})


def test_engineered_features_are_created():
    df = generate_procurement_payments(n_samples=100, random_state=8)
    out = add_engineered_features(df)
    assert "invoice_to_contract_ratio" in out.columns
    assert "near_approval_threshold" in out.columns
    assert "log_invoice_amount" in out.columns


def test_baseline_model_can_fit_small_sample():
    df = generate_procurement_payments(n_samples=300, random_state=9)
    split = split_features_target(df, use_engineered_features=False)
    model = build_baseline_model(split.X_train)
    model.fit(split.X_train, split.y_train)
    preds = model.predict(split.X_test)
    assert len(preds) == len(split.y_test)
