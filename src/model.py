"""Training, evaluation, threshold optimization, and SHAP explainability pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "tickets.csv"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
BUNDLE_PATH = ARTIFACTS_DIR / "model_bundle.joblib"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"

NUMERIC_FEATURES = [
    "account_arr_k",
    "open_tickets_in_org",
    "sentiment_score",
    "description_length",
    "has_error_code",
    "created_hour",
    "is_weekend",
    "agent_queue_load",
    "past_30d_breaches",
]
CATEGORICAL_FEATURES = [
    "customer_tier",
    "ticket_channel",
    "issue_category",
]
ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET_COL = "escalated"

FEATURE_LABELS = {
    "customer_tier": "Customer Tier",
    "account_arr_k": "Account ARR ($k)",
    "open_tickets_in_org": "Open Org Tickets",
    "ticket_channel": "Ticket Channel",
    "issue_category": "Issue Category",
    "sentiment_score": "Customer Sentiment",
    "description_length": "Description Length",
    "has_error_code": "Has Error Code",
    "created_hour": "Created Hour (UTC)",
    "is_weekend": "Is Weekend",
    "agent_queue_load": "Agent Queue Load",
    "past_30d_breaches": "Past 30d Breaches",
}


def load_dataset(csv_path: Path = DATA_PATH) -> pd.DataFrame:
    """Load the generated ticket dataset."""
    return pd.read_csv(csv_path)


def build_preprocessor() -> ColumnTransformer:
    """Build scikit-learn ColumnTransformer for intake features."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
    )


def _precision_at_top_k(y_true: np.ndarray, y_prob: np.ndarray, top_frac: float = 0.15) -> float:
    """Compute precision among the top-k fraction of predicted probabilities."""
    n_top = max(1, int(np.ceil(len(y_true) * top_frac)))
    top_idx = np.argsort(y_prob)[::-1][:n_top]
    return float(np.mean(y_true[top_idx]))


def _evaluate_predictions(
    y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.50
) -> dict[str, float]:
    """Compute binary classification & ranking metrics."""
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "precision_at_top_15_pct": round(_precision_at_top_k(y_true, y_prob, 0.15), 4),
    }


def compute_threshold_sweep(
    y_true: np.ndarray, y_prob: np.ndarray, thresholds: np.ndarray | None = None
) -> list[dict[str, float | int]]:
    """Evaluate precision, recall, F1, alert volume, and confusion counts across thresholds."""
    if thresholds is None:
        thresholds = np.round(np.arange(0.10, 0.91, 0.05), 2)

    total = len(y_true)
    total_positives = max(1, int(np.sum(y_true)))
    sweep = []

    for thr in thresholds:
        y_pred = (y_prob >= thr).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        flagged = int(tp + fp)
        sweep.append({
            "threshold": float(round(thr, 2)),
            "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
            "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
            "tp": int(tp),
            "fp": int(fp),
            "tn": int(tn),
            "fn": int(fn),
            "alert_volume": flagged,
            "alert_volume_pct": round(100.0 * flagged / total, 2),
            "breaches_caught_pct": round(100.0 * int(tp) / total_positives, 2),
        })
    return sweep


def _downsample_pr_curve(y_true: np.ndarray, y_prob: np.ndarray, max_points: int = 160) -> dict[str, list[float]]:
    """Compute and downsample precision-recall curve for compact JSON serialization."""
    prec, rec, _ = precision_recall_curve(y_true, y_prob)
    if len(prec) > max_points:
        idx = np.linspace(0, len(prec) - 1, max_points, dtype=int)
        prec = prec[idx]
        rec = rec[idx]
    return {
        "precision": [round(float(p), 4) for p in prec],
        "recall": [round(float(r), 4) for r in rec],
    }


def _map_transformed_to_original(preprocessor: ColumnTransformer) -> list[tuple[str, list[int]]]:
    """Map transformed column indices back to the original 12 intake features."""
    mapping: list[tuple[str, list[int]]] = []
    idx = 0
    for feat in NUMERIC_FEATURES:
        mapping.append((feat, [idx]))
        idx += 1

    ohe: OneHotEncoder = preprocessor.named_transformers_["cat"]
    for feat, cats in zip(CATEGORICAL_FEATURES, ohe.categories_):
        cat_indices = list(range(idx, idx + len(cats)))
        mapping.append((feat, cat_indices))
        idx += len(cats)
    return mapping


def _extract_shap_values(explainer: shap.TreeExplainer, X_transformed: np.ndarray) -> tuple[np.ndarray, float]:
    """Extract 2D SHAP array (n_samples, n_features) and scalar base value."""
    raw_shap = explainer.shap_values(X_transformed)
    if isinstance(raw_shap, list):
        shap_arr = np.asarray(raw_shap[1], dtype=float)
    else:
        shap_arr = np.asarray(raw_shap, dtype=float)
        if shap_arr.ndim == 3:
            shap_arr = shap_arr[:, :, 1]

    expected = explainer.expected_value
    if isinstance(expected, (list, np.ndarray)):
        expected_arr = np.asarray(expected, dtype=float).ravel()
        base_val = float(expected_arr[-1])
    else:
        base_val = float(expected)

    return shap_arr, base_val


def explain_single_ticket(bundle: dict[str, Any], row_df: pd.DataFrame) -> dict[str, Any]:
    """Return predicted probability and per-feature SHAP contributions for one ticket.

    One-hot encoded dummy SHAP values are summed back to their parent intake
    feature (exact due to SHAP additivity in log-odds space).
    """
    if len(row_df) != 1:
        raise ValueError("explain_single_ticket expects a single-row DataFrame.")

    row_features = row_df[ALL_FEATURES].copy()
    preprocessor: ColumnTransformer = bundle["xgb_preprocessor"]
    xgb_model: XGBClassifier = bundle["xgb_model"]
    feature_groups: list[tuple[str, list[int]]] = bundle["feature_groups"]

    X_trans = preprocessor.transform(row_features)
    prob = float(xgb_model.predict_proba(X_trans)[0, 1])

    explainer = shap.TreeExplainer(xgb_model)
    shap_arr, base_val = _extract_shap_values(explainer, X_trans)
    row_shap = shap_arr[0]

    contributions = []
    for feat_name, col_indices in feature_groups:
        feat_shap = float(np.sum(row_shap[col_indices]))
        raw_val = row_features.iloc[0][feat_name]
        if isinstance(raw_val, (np.integer, int)):
            display_val: Any = int(raw_val)
        elif isinstance(raw_val, (np.floating, float)):
            display_val = round(float(raw_val), 3)
        else:
            display_val = str(raw_val)

        contributions.append({
            "feature": feat_name,
            "label": FEATURE_LABELS.get(feat_name, feat_name),
            "value": display_val,
            "shap_value": round(feat_shap, 5),
            "abs_shap": round(abs(feat_shap), 5),
        })

    contributions.sort(key=lambda item: item["abs_shap"], reverse=True)
    predicted_log_odds = base_val + sum(item["shap_value"] for item in contributions)

    return {
        "probability": round(prob, 4),
        "base_value": round(base_val, 5),
        "predicted_log_odds": round(predicted_log_odds, 5),
        "contributions": contributions,
    }


def train_and_evaluate(
    csv_path: Path = DATA_PATH,
    bundle_path: Path = BUNDLE_PATH,
    metrics_path: Path = METRICS_PATH,
    random_state: int = 42,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Train Logistic Regression vs XGBoost, compute SHAP & metrics, and save artifacts."""
    df = load_dataset(csv_path)
    X = df[ALL_FEATURES].copy()
    y = df[TARGET_COL].to_numpy(dtype=int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=random_state
    )

    n_neg = int((y_train == 0).sum())
    n_pos = int((y_train == 1).sum())
    scale_pos_weight = round(n_neg / max(1, n_pos), 3)

    # 1. Baseline: Logistic Regression
    lr_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                    C=1.0,
                    random_state=random_state,
                ),
            ),
        ]
    )
    lr_pipeline.fit(X_train, y_train)
    lr_probs = lr_pipeline.predict_proba(X_test)[:, 1]
    lr_metrics = _evaluate_predictions(y_test, lr_probs, threshold=0.50)

    # 2. Challenger / Production Model: XGBoost
    xgb_preprocessor = build_preprocessor()
    X_train_trans = xgb_preprocessor.fit_transform(X_train)
    X_test_trans = xgb_preprocessor.transform(X_test)

    xgb_model = XGBClassifier(
        n_estimators=260,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.85,
        min_child_weight=5,
        reg_lambda=2.0,
        scale_pos_weight=scale_pos_weight,
        eval_metric="aucpr",
        random_state=random_state,
        n_jobs=4,
    )
    xgb_model.fit(X_train_trans, y_train)
    xgb_probs = xgb_model.predict_proba(X_test_trans)[:, 1]
    xgb_metrics = _evaluate_predictions(y_test, xgb_probs, threshold=0.50)

    # 3. Threshold sweep & PR curves
    threshold_sweep = compute_threshold_sweep(y_test, xgb_probs)
    best_f1_row = max(threshold_sweep, key=lambda r: r["f1"])

    pr_curves = {
        "logistic_regression": _downsample_pr_curve(y_test, lr_probs),
        "xgboost": _downsample_pr_curve(y_test, xgb_probs),
    }

    # 4. Global SHAP importance (on up to 1,000 stratified test tickets)
    feature_groups = _map_transformed_to_original(xgb_preprocessor)
    sample_n = min(1000, len(X_test_trans))
    rng = np.random.default_rng(random_state)
    sample_idx = rng.choice(len(X_test_trans), size=sample_n, replace=False)
    X_shap_sample = X_test_trans[sample_idx]

    explainer = shap.TreeExplainer(xgb_model)
    shap_arr, base_val = _extract_shap_values(explainer, X_shap_sample)

    global_shap = []
    for feat_name, col_indices in feature_groups:
        agg_shap = np.sum(shap_arr[:, col_indices], axis=1)
        mean_abs = float(np.mean(np.abs(agg_shap)))
        mean_signed = float(np.mean(agg_shap))
        global_shap.append({
            "feature": feat_name,
            "label": FEATURE_LABELS.get(feat_name, feat_name),
            "mean_abs_shap": round(mean_abs, 5),
            "mean_shap": round(mean_signed, 5),
        })
    global_shap.sort(key=lambda item: item["mean_abs_shap"], reverse=True)

    # 5. Persist artifacts
    artifacts_dir = bundle_path.parent
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    metrics_payload: dict[str, Any] = {
        "dataset": {
            "total_tickets": int(len(df)),
            "train_tickets": int(len(X_train)),
            "test_tickets": int(len(X_test)),
            "positive_rate_pct": round(float(df[TARGET_COL].mean() * 100.0), 2),
            "scale_pos_weight": float(scale_pos_weight),
        },
        "models": {
            "logistic_regression": lr_metrics,
            "xgboost": xgb_metrics,
        },
        "recommended_threshold": best_f1_row,
        "threshold_sweep": threshold_sweep,
        "pr_curves": pr_curves,
        "global_shap": global_shap,
        "shap_base_value": round(base_val, 5),
    }

    bundle_payload: dict[str, Any] = {
        "lr_pipeline": lr_pipeline,
        "xgb_preprocessor": xgb_preprocessor,
        "xgb_model": xgb_model,
        "feature_groups": feature_groups,
        "all_features": ALL_FEATURES,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "feature_labels": FEATURE_LABELS,
        "metrics": metrics_payload,
        "test_predictions": {
            "y_test": y_test,
            "lr_probs": lr_probs,
            "xgb_probs": xgb_probs,
        },
    }

    joblib.dump(bundle_payload, bundle_path, compress=3)
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    print(
        f"Training complete | LR PR-AUC={lr_metrics['pr_auc']:.4f} vs "
        f"XGB PR-AUC={xgb_metrics['pr_auc']:.4f} | "
        f"XGB ROC-AUC={xgb_metrics['roc_auc']:.4f} | "
        f"P@Top15%={xgb_metrics['precision_at_top_15_pct']:.4f}"
    )
    return bundle_payload, metrics_payload


def main() -> None:
    """Run training & evaluation CLI entrypoint."""
    train_and_evaluate()


if __name__ == "__main__":
    main()
