"""Run the complete procurement payment fraud-risk experiment.

Usage:
    python experiments/run_experiment.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.baseline import build_baseline_model
from src.data_generator import save_synthetic_data
from src.evaluation import evaluate_model, metrics_to_frame
from src.model import build_improved_model
from src.preprocessing import split_features_target
from src.visualization import plot_metric_comparison


def main() -> None:
    data_path = ROOT / "data" / "synthetic_payments.csv"
    output_dir = ROOT / "outputs"
    output_dir.mkdir(exist_ok=True)

    print("Generating synthetic procurement payment data...")
    save_synthetic_data(data_path, n_samples=6000, random_state=42)
    df = pd.read_csv(data_path)
    label_rate = df["fraud_risk_label"].mean()
    print(f"Saved dataset to {data_path.relative_to(ROOT)}")
    print(f"Synthetic fraud-risk label rate: {label_rate:.3f}")

    print("Training baseline logistic regression on raw features...")
    raw_split = split_features_target(df, use_engineered_features=False)
    baseline = build_baseline_model(raw_split.X_train)
    baseline.fit(raw_split.X_train, raw_split.y_train)
    baseline_metrics = evaluate_model(
        baseline, raw_split.X_test, raw_split.y_test, "Baseline: logistic regression"
    )

    print("Training improved random forest with engineered risk indicators...")
    engineered_split = split_features_target(df, use_engineered_features=True)
    improved = build_improved_model(engineered_split.X_train, random_state=42)
    improved.fit(engineered_split.X_train, engineered_split.y_train)
    improved_metrics = evaluate_model(
        improved,
        engineered_split.X_test,
        engineered_split.y_test,
        "Improved: engineered random forest",
    )

    metrics = metrics_to_frame(baseline_metrics, improved_metrics)
    metrics_path = output_dir / "metrics.csv"
    chart_path = output_dir / "metric_comparison.png"
    metrics.to_csv(metrics_path, index=False)
    plot_metric_comparison(metrics, chart_path)

    print("\nModel comparison:")
    print(metrics.round(3).to_string(index=False))
    print(f"\nSaved metrics to {metrics_path.relative_to(ROOT)}")
    print(f"Saved chart to {chart_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
