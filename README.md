# Secure Financial Transaction Fraud Detection and Monitoring System

[![Python 3.8+](https://img.shields.io/badge/python-3.8%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.26%2B-FF4B4B.svg)](https://streamlit.io/)
[![XGBoost](https://img.shields.io/badge/XGBoost-Ensemble-green.svg)](https://xgboost.readthedocs.io/)
[![SHAP](https://img.shields.io/badge/XAI-SHAP%20%26%20LIME-orange.svg)](https://shap.readthedocs.io/)

> **Prototype Disclaimer:** This is an academic/research prototype implementing **RBI-aligned** security concepts (2FA simulation, RBAC, hash-chained audit logs, PII masking, and rate limiting). It is **NOT** approved, certified, audited, or endorsed by the Reserve Bank of India (RBI). Monitoring views replay held-out test records and are **NOT** connected to a live banking feed.

---

## 📌 Overview

The **Secure Financial Transaction Fraud Detection and Monitoring System** combines:

1. **Leakage-Free Data Preprocessing & Temporal Splits**: Chronological **60% train / 20% validation / 20% test** splits with zero duplicate-merge inflation and preprocessing (`StandardScaler`, `TargetEncoder`) fit strictly on training data.
2. **Deposit/Withdrawal & Causal Account Behavior Features** (`src/features/behavior_features.py`): 43 model features computed **exclusively from pre-transaction information** (excluding `balance_after`, IDs, raw timestamps, and labels):
   - Deposit, withdrawal, transfer, and payment indicators + signed flow
   - Prior deposit/withdrawal counts, totals, deposit-to-withdrawal ratio, `withdrawal_after_deposit_hours`, `balance_drain_ratio`, `is_rapid_drain`
   - Account rolling statistics (`prior_amt_mean`, `prior_amt_std`, `prior_amt_max`, `amt_to_avg_ratio`, `amt_zscore`, `is_high_value`)
   - Velocity & novelty signals (`tx_count_1h`, `tx_count_24h`, `prior_outflow_count_24h`, `is_new_merchant_for_acct`, `is_new_channel_for_acct`, `is_night_tx`)
3. **Validation-Driven Training + Hybrid Rule Engine**:
   - SMOTE-Tomek applied **only** to training split.
   - Optuna hyperparameter tuning, decision thresholds, and ensemble weights selected strictly on the **validation** split — held-out **test** evaluated once.
   - Deterministic pre-transaction rule engine (`src/models/rules_engine.py`, rules `R01`–`R06`) combined with ML probabilities into a composite risk score and recommended action (`ALLOW`, `STEP_UP_2FA`, `MANUAL_REVIEW`, `HOLD_TRANSACTION`).
4. **Explainable AI (SHAP & LIME)**: Global feature impact plots and transaction-level waterfall/LIME explanations.
5. **RBI-Aligned Security Controls Prototype** (`src/security/rbi_security.py`):
   - **2FA Simulation**: Local HMAC-SHA256 6-digit TOTP with expiry, replay protection, and 3-attempt lockout (no SMS/email gateway).
   - **RBAC**: Least-privilege roles (`VIEWER`, `ANALYST`, `COMPLIANCE_OFFICER`, `ADMIN`) with audit logging on every check.
   - **Data Masking**: Account IDs and balances masked by default; unmasked view requires role + verified 2FA simulation + rate-limit allowance.
   - **Tamper-Evident Audit Logging**: Append-only SHA-256 hash-chained JSONL (`logs/audit_log.jsonl`) with integrity verifier.
   - **Rate Limiting**: Sliding-window throttling per `(actor, action)` with automatic audit logging.
6. **Interactive Streamlit Dashboard** (`dashboard/app.py`): Includes **Home**, **Model Performance**, **Transaction Explanation**, **Monitoring Prototype (Replay)**, and **RBI Security & Compliance Monitoring**.

---

## 📁 Repository Structure

```
financial-fraud-detection-master/
├── dashboard/
│   ├── app.py                        # Streamlit dashboard (including RBI Security & Compliance Monitoring)
│   └── README.md
├── data/processed/                   # Temporal splits, feature_names.txt, split_summary.json
├── models/                           # Saved models, visualizations, explanations, metrics_summary.json
├── src/
│   ├── data/preprocess.py            # Chronological, leakage-free preprocessing (60/20/20)
│   ├── features/
│   │   ├── behavior_features.py      # Strictly causal deposit/withdrawal & behavior features
│   │   └── resampling.py             # SMOTE, SMOTE-Tomek, SMOTE-ENN, ADASYN, hybrid
│   ├── models/
│   │   ├── train_model.py            # Validation-only tuning, thresholds & ensemble weights
│   │   ├── rules_engine.py           # Hybrid pre-transaction fraud rules (R01-R06)
│   │   └── explainability.py         # SHAP (TreeExplainer) & LIME report generator
│   ├── security/
│   │   └── rbi_security.py           # Prototype 2FA simulation, RBAC, audit logs, masking, rate limits
│   └── visualization/visualization.py
├── tests/
│   ├── verify_no_leakage.py          # Automated causality, exclusion & temporal-order tests
│   └── verify_security.py            # Unit tests for masking, RBAC, 2FA, hash chain & rate limits
├── generate_dataset.py               # Chronological synthetic deposit/withdrawal dataset generator
└── requirements.txt
```

---

## 🚀 Running the Complete Pipeline

```bash
# 1. Generate chronological synthetic dataset (6,000 rows, 3.5% fraud)
python generate_dataset.py

# 2. Leakage-free preprocessing & temporal 60/20/20 split
python src/data/preprocess.py

# 3. Verify zero data leakage & security controls
python tests/verify_no_leakage.py
python tests/verify_security.py

# 4. Train models (SMOTE-Tomek on train only; tuning/thresholds/weights on validation only)
python src/models/train_model.py

# 5. Generate plots & XAI explanations (run from respective folders)
cd src/visualization && python visualization.py && cd ../..
cd src/models && python explainability.py && cd ../..

# 6. Launch Streamlit dashboard
streamlit run dashboard/app.py
```

---

## 📊 Latest Results (Validation-Tuned, Held-Out Test Evaluation)

Temporal split: **Train** `3,600` (`124` fraud) · **Validation** `1,200` (`43` fraud) · **Test** `1,200` (`43` fraud).

| Model | Val Threshold | Val F1 | Val PR-AUC | Test Precision | Test Recall | Test F1 | Test AUC-ROC | Test PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | 0.7800 | 0.6829 | 0.7060 | **0.7632** | 0.6744 | 0.7160 | 0.9767 | 0.7581 |
| **Random Forest** | 0.5400 | 0.7317 | 0.7941 | 0.7292 | **0.8140** | **0.7692** | 0.9754 | 0.8444 |
| **XGBoost** | 0.4400 | 0.7778 | **0.8754** | 0.6800 | 0.7907 | 0.7312 | **0.9884** | **0.8570** |
| **LightGBM** | 0.2900 | **0.7826** | 0.8572 | 0.6731 | **0.8140** | 0.7368 | 0.9833 | 0.8500 |
| **Ensemble (Val-Weighted)** | 0.4400 | 0.7778 | **0.8754** | 0.6800 | 0.7907 | 0.7312 | **0.9884** | **0.8570** |

*Note: Ensemble grid search on validation PR-AUC selected `[RF=0.0, XGB=1.0, LGB=0.0]`. Results come from synthetic data and do not represent production banking accuracy.*

---

## 📄 License

Distributed under the MIT License.
