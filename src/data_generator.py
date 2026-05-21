"""Synthetic data generator for procurement payment fraud research prototype.

The generated records imitate public-sector procurement payment transactions.
The target variable is a simulated fraud-risk label, not evidence of actual fraud.
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-x))


def generate_procurement_payments(
    n_samples: int = 6000,
    random_state: int = 42,
) -> pd.DataFrame:
    """Generate synthetic procurement payment records.

    Parameters
    ----------
    n_samples:
        Number of synthetic payment transactions.
    random_state:
        Random seed for reproducibility.

    Returns
    -------
    pandas.DataFrame
        Synthetic transaction-level dataset with a binary fraud_risk_label.
    """
    rng = np.random.default_rng(random_state)

    agencies = [f"agency_{i:02d}" for i in range(1, 16)]
    vendors = [f"vendor_{i:03d}" for i in range(1, 251)]
    procurement_types = ["open_bid", "framework", "emergency", "single_source"]
    categories = ["it_services", "medical_supplies", "construction", "office_goods", "logistics"]

    agency = rng.choice(agencies, size=n_samples)
    vendor = rng.choice(vendors, size=n_samples)
    procurement_type = rng.choice(procurement_types, size=n_samples, p=[0.48, 0.28, 0.12, 0.12])
    category = rng.choice(categories, size=n_samples, p=[0.25, 0.18, 0.20, 0.22, 0.15])

    contract_value = rng.lognormal(mean=10.2, sigma=0.85, size=n_samples)
    invoice_amount = contract_value * rng.uniform(0.08, 0.95, size=n_samples)

    # Some transactions are suspiciously close to internal approval thresholds.
    thresholds = np.array([10000, 25000, 50000, 100000])
    near_threshold_mask = rng.random(n_samples) < 0.16
    near_threshold_values = rng.choice(thresholds, size=n_samples) * rng.uniform(0.94, 0.999, size=n_samples)
    invoice_amount = np.where(near_threshold_mask, near_threshold_values, invoice_amount)

    days_between_award_and_invoice = rng.gamma(shape=3.0, scale=15.0, size=n_samples).astype(int)
    invoice_delay_days = rng.normal(loc=4, scale=12, size=n_samples).round().astype(int)
    prior_vendor_contracts = rng.poisson(lam=3.2, size=n_samples)
    amendment_count = rng.poisson(lam=0.45, size=n_samples)
    competitive_bids = rng.poisson(lam=3.0, size=n_samples) + 1
    delivery_delay_days = rng.normal(loc=2, scale=10, size=n_samples).round().astype(int)

    is_round_amount = (invoice_amount % 1000 < 30).astype(int)
    is_emergency = (procurement_type == "emergency").astype(int)
    is_single_source = (procurement_type == "single_source").astype(int)
    low_competition = (competitive_bids <= 2).astype(int)
    high_amendments = (amendment_count >= 2).astype(int)
    delayed_delivery = (delivery_delay_days > 14).astype(int)

    # Latent risk model used only to create a controlled synthetic label.
    amount_scale = np.log1p(invoice_amount) - np.log1p(np.median(invoice_amount))
    risk_score = (
        -3.4
        + 0.80 * near_threshold_mask.astype(int)
        + 0.70 * is_single_source
        + 0.55 * is_emergency
        + 0.48 * low_competition
        + 0.50 * high_amendments
        + 0.42 * delayed_delivery
        + 0.30 * is_round_amount
        + 0.20 * amount_scale
        + rng.normal(0, 0.35, size=n_samples)
    )
    probability = _sigmoid(risk_score)
    fraud_risk_label = rng.binomial(1, probability)

    df = pd.DataFrame(
        {
            "payment_id": [f"PAY-{i:06d}" for i in range(n_samples)],
            "agency_id": agency,
            "vendor_id": vendor,
            "procurement_type": procurement_type,
            "category": category,
            "contract_value": contract_value.round(2),
            "invoice_amount": invoice_amount.round(2),
            "days_between_award_and_invoice": days_between_award_and_invoice,
            "invoice_delay_days": invoice_delay_days,
            "prior_vendor_contracts": prior_vendor_contracts,
            "amendment_count": amendment_count,
            "competitive_bids": competitive_bids,
            "delivery_delay_days": delivery_delay_days,
            "fraud_risk_label": fraud_risk_label,
        }
    )
    return df


def save_synthetic_data(output_path: str | Path, n_samples: int = 6000, random_state: int = 42) -> Path:
    """Generate and save synthetic data to CSV."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = generate_procurement_payments(n_samples=n_samples, random_state=random_state)
    df.to_csv(output_path, index=False)
    return output_path


if __name__ == "__main__":
    save_synthetic_data(Path("data") / "synthetic_payments.csv")
