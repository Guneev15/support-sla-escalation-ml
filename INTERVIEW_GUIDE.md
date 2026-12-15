# Interview & Portfolio Defense Guide — Support SLA Escalation ML

Use this guide to walk recruiters and hiring managers through every modeling, operational, and engineering decision in `support-sla-escalation-ml`.

---

## 60-Second Executive Pitch

> "I built an early-warning triage system for B2B SaaS support operations that predicts SLA breaches and engineering escalations **at the moment a ticket is created**, where the positive rate is **14.50%**.
> Using strictly intake-time features to prevent target leakage, I trained an imbalance-weighted **XGBoost** classifier (`scale_pos_weight = 5.897`) inside a `scikit-learn` `ColumnTransformer` pipeline. On a held-out test set of **2,400 tickets**, XGBoost outperformed a balanced Logistic Regression baseline by **+0.0713 PR-AUC** (`0.5387` vs `0.4674`) and achieved **52.50% Precision@Top-15%** (`3.62x` lift over base rate). Finally, I built an interactive **Streamlit + Plotly** dashboard with a decision-threshold simulator and per-ticket **SHAP** waterfall explanations so on-call engineers immediately see *why* a ticket was flagged."

---

## High-Yield Interview Q&A

### 1. How did you prevent target leakage?
- Only features observable **at ticket creation** (`t = 0`) are included in `ALL_FEATURES` (12 features: `customer_tier`, `account_arr_k`, `open_tickets_in_org`, `ticket_channel`, `issue_category`, `sentiment_score`, `description_length`, `has_error_code`, `created_hour`, `is_weekend`, `agent_queue_load`, `past_30d_breaches`).
- `ticket_id` is explicitly excluded, and post-intake signals (first-reply latency, reassignment count, total handle time) are omitted because they leak the outcome.

### 2. Why did you optimize for PR-AUC and Precision@Top-15% instead of Accuracy or ROC-AUC alone?
- With a **14.50%** escalation rate, predicting all negatives yields **85.50% accuracy** with zero business value.
- **ROC-AUC** (`0.8022` XGBoost vs `0.7793` LR) can look optimistic on imbalanced data because the false-positive rate denominator (`TN + FP = 2,052`) is huge.
- **PR-AUC** (`0.5387` XGBoost vs `0.4674` LR) directly measures precision across recall levels on the positive class, and **Precision@Top-15%** (`52.50%`) maps straight to support triage capacity ("If engineers can only proactively inspect 15% of incoming tickets, how often are they right?").

### 3. Why did XGBoost beat Logistic Regression here?
- Escalation risk in support ops is driven by **non-linear threshold knees and interactions**—for example, `agent_queue_load >= 21` combined with `has_error_code = 1` and `issue_category in {"API", "DataSync"}`, or Enterprise tier + negative sentiment + repeat 30-day breaches.
- Linear models cannot capture those multi-way interactions without manual feature crossing, whereas depth-4 gradient-boosted trees learn them natively, raising PR-AUC from `0.4674` to `0.5387` and F1@0.50 from `0.4188` to `0.4890`.

### 4. How did you handle one-hot encoded features in SHAP explanations?
- In `src/model.py` (`explain_single_ticket`), `shap.TreeExplainer` produces log-odds SHAP values for each preprocessed column (including one-hot dummies for `customer_tier`, `ticket_channel`, and `issue_category`).
- Because SHAP values are **exact and additive in log-odds space**, summing the dummy SHAP values back to their parent categorical feature preserves the exact equation `base_value + sum(contributions) == predicted_log_odds` (verified by unit test `test_explain_single_ticket_shap`) while keeping the Waterfall chart human-readable for support managers.

### 5. How do you choose the production decision threshold?
- Using `threshold_sweep` (`0.10` to `0.90`):
  - **High-Recall Mode (`0.35`)**: Catches **75.29%** of breaches while alerting on **40.88%** of tickets (`26.71%` precision).
  - **Balanced F1 Mode (`0.60`, optimal F1 = `0.5426`)**: Catches **59.48%** of breaches while alerting on only **17.29%** of tickets (`49.88%` precision).
  - **High-Precision Pager Mode (`0.75`)**: **63.86%** precision, alerting on just **10.38%** of tickets while still catching **45.69%** of breaches.
