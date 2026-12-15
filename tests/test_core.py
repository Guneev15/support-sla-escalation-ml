"""Unit tests for the SaaS Support SLA Breach & Escalation ML pipeline."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.data_generator import generate_tickets
from src.model import (
    ALL_FEATURES,
    BUNDLE_PATH,
    DATA_PATH,
    METRICS_PATH,
    explain_single_ticket,
)


class TestSupportSlaPipeline(unittest.TestCase):
    """Validate deterministic generation, zero leakage, metrics, and SHAP."""

    def test_generator_determinism_and_ranges(self) -> None:
        df1 = generate_tickets(n_tickets=500, seed=42)
        df2 = generate_tickets(n_tickets=500, seed=42)
        pd.testing.assert_frame_equal(df1, df2)

        expected_cols = {"ticket_id", *ALL_FEATURES, "escalated"}
        self.assertEqual(set(df1.columns), expected_cols)
        self.assertFalse(df1.isna().any().any())
        self.assertTrue(((df1["sentiment_score"] >= -1.0) & (df1["sentiment_score"] <= 1.0)).all())
        self.assertTrue(set(df1["has_error_code"].unique()).issubset({0, 1}))
        self.assertTrue(set(df1["is_weekend"].unique()).issubset({0, 1}))
        self.assertTrue(set(df1["escalated"].unique()).issubset({0, 1}))

    def test_zero_leakage_feature_list(self) -> None:
        self.assertEqual(len(ALL_FEATURES), 12)
        self.assertNotIn("escalated", ALL_FEATURES)
        self.assertNotIn("ticket_id", ALL_FEATURES)

    def test_persisted_dataset_and_artifacts(self) -> None:
        self.assertTrue(Path(DATA_PATH).exists(), "data/tickets.csv must exist")
        self.assertTrue(Path(BUNDLE_PATH).exists(), "artifacts/model_bundle.joblib must exist")
        self.assertTrue(Path(METRICS_PATH).exists(), "artifacts/metrics.json must exist")

        df = pd.read_csv(DATA_PATH)
        self.assertEqual(len(df), 12000)
        pos_rate = df["escalated"].mean()
        self.assertGreaterEqual(pos_rate, 0.11)
        self.assertLessEqual(pos_rate, 0.17)

        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            metrics = json.load(f)

        lr_pr = metrics["models"]["logistic_regression"]["pr_auc"]
        xgb_pr = metrics["models"]["xgboost"]["pr_auc"]
        self.assertGreater(xgb_pr, lr_pr, "XGBoost should outperform Logistic Regression on PR-AUC")

        sweep = metrics["threshold_sweep"]
        self.assertEqual(sweep[0]["threshold"], 0.10)
        self.assertEqual(sweep[-1]["threshold"], 0.90)
        recalls = [row["recall"] for row in sweep]
        self.assertTrue(all(recalls[i] >= recalls[i + 1] for i in range(len(recalls) - 1)))

    def test_explain_single_ticket_shap(self) -> None:
        bundle = joblib.load(BUNDLE_PATH)
        sample_row = pd.DataFrame([{
            "customer_tier": "Enterprise",
            "account_arr_k": 180.0,
            "open_tickets_in_org": 6,
            "ticket_channel": "API_Alert",
            "issue_category": "DataSync",
            "sentiment_score": -0.65,
            "description_length": 920,
            "has_error_code": 1,
            "created_hour": 22,
            "is_weekend": 1,
            "agent_queue_load": 28,
            "past_30d_breaches": 3,
        }])

        explanation = explain_single_ticket(bundle, sample_row)
        self.assertGreaterEqual(explanation["probability"], 0.0)
        self.assertLessEqual(explanation["probability"], 1.0)
        self.assertEqual(len(explanation["contributions"]), len(ALL_FEATURES))

        shap_sum = sum(c["shap_value"] for c in explanation["contributions"])
        self.assertAlmostEqual(
            explanation["base_value"] + shap_sum,
            explanation["predicted_log_odds"],
            places=3,
        )

        # Single-row validation error check
        with self.assertRaises(ValueError):
            explain_single_ticket(bundle, pd.concat([sample_row, sample_row], ignore_index=True))


if __name__ == "__main__":
    unittest.main()
