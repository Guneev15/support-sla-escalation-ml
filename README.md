# SaaS Support Ticket SLA Breach & Engineering Escalation Early-Warning System

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://support-sla-escalat-effv4hdnmkg68hb9tqkn4n.streamlit.app/)
**Live Demo:** https://support-sla-escalat-effv4hdnmkg68hb9tqkn4n.streamlit.app/

An end-to-end imbalanced tabular machine learning and SHAP explainability system that predicts B2B SaaS support ticket SLA breaches and engineering escalations **strictly at ticket creation time** (zero target leakage).

---

## Business Problem

In B2B SaaS support operations, only **14.50%** of incoming tickets breach their SLA or require Level-3 engineering escalation—yet those minority incidents drive disproportionate Enterprise churn and on-call burnout.

This system scores every ticket at intake so triage leads can proactively route high-risk incidents before an SLA timer expires, backed by exact per-ticket **SHAP** explanations.

---

## Key Results (Held-Out Test Set, `n = 2,400`)

| Model | PR-AUC | ROC-AUC | Precision @ 0.50 | Recall @ 0.50 | F1 @ 0.50 | Precision @ Top-15% |
|---|---:|---:|---:|---:|---:|---:|
| **Logistic Regression** (`class_weight="balanced"`) | 0.4674 | 0.7793 | 0.3030 | 0.6782 | 0.4188 | 0.4583 |
| **XGBoost** (`scale_pos_weight=5.897`) | **0.5387** | **0.8022** | **0.3954** | 0.6408 | **0.4890** | **0.5250** |

- **PR-AUC Lift**: `+0.0713` over Logistic Regression (random baseline = `0.1450`).
- **Top-15% Triage Queue**: `52.50%` precision (`3.62x` lift over the `14.50%` base rate).
- **Recommended F1 Operating Point (`threshold = 0.60`)**: Catches **59.48%** of all escalations (`207 / 348`) while alerting on only **17.29%** of ticket volume (`415 / 2,400`), with `49.88%` precision and `0.5426` F1.

### Top Global SHAP Drivers (`mean |SHAP|` in Log-Odds)

1. **Agent Queue Load** (`0.4920`)
2. **Has Error Code** (`0.3552`)
3. **Issue Category** (`0.2522`)
4. **Past 30d Breaches** (`0.2388`)
5. **Account ARR ($k)** (`0.2338`)
6. **Customer Sentiment** (`0.2029`)

---

## Project Architecture

```text
support-sla-escalation-ml/
├── .streamlit/config.toml      # Dark slate executive theme
├── artifacts/
│   ├── metrics.json            # Evaluation metrics, threshold sweep, PR curves, SHAP summary
│   └── model_bundle.joblib     # Trained LR baseline, XGBoost preprocessor + model, metadata
├── data/
│   └── tickets.csv             # 12,000 deterministic intake tickets (seed=42)
├── notebooks/
│   └── walkthrough.ipynb       # Reproducible EDA, modeling, threshold & SHAP walkthrough
├── src/
│   ├── __init__.py
│   ├── data_generator.py       # Zero-leakage deterministic ticket simulator
│   └── model.py                # Training, evaluation, threshold sweep, explain_single_ticket()
├── tests/
│   └── test_core.py            # Unit tests (determinism, zero leakage, metrics, SHAP additivity)
├── app.py                      # 4-tab Streamlit + Plotly executive triage & SHAP dashboard
├── INTERVIEW_GUIDE.md          # Senior DS interview talking points & deep-dive Q&A
└── requirements.txt
```

---

## Quickstart

```bash
pip install -r requirements.txt

# 1. Generate deterministic dataset (12,000 tickets, 14.50% escalation rate)
python -m src.data_generator

# 2. Train Logistic Regression vs XGBoost, compute SHAP & threshold sweep
python -m src.model

# 3. Run unit tests
python -m unittest discover -s tests -v

# 4. Launch interactive dashboard
streamlit run app.py
```
