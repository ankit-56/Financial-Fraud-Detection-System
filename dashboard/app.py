"""
Streamlit Dashboard for the
Secure Financial Transaction Fraud Detection and Monitoring System.

NOTE:
- Monitoring page is explicitly a PROTOTYPE replay of held-out test records
  (NOT a live production banking feed).
- Security controls (2FA simulation, RBAC, audit logs, masking, rate limiting)
  are RBI-aligned educational prototype controls and are NOT approved or
  certified by the Reserve Bank of India (RBI).
"""

import json
import os
import sys
import joblib
import lime.lime_tabular
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import shap
import streamlit as st
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score, average_precision_score

# Add project root & src to path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from src.models.rules_engine import RULE_DEFINITIONS, evaluate_batch_rules, evaluate_transaction_rules
from src.security.rbi_security import (
    DEFAULT_RATE_LIMITS,
    PERMISSIONS,
    RBI_COMPLIANCE_DISCLAIMER,
    AuditLogger,
    RBACManager,
    RateLimiter,
    Role,
    TwoFactorSimulator,
    mask_account,
    mask_dataframe,
)
from src.visualization.visualization import (
    create_interactive_confusion_matrix,
    create_interactive_feature_importance,
    create_interactive_precision_recall_curve,
    create_interactive_roc_curve,
)

APP_TITLE = "Secure Financial Transaction Fraud Detection and Monitoring System"

st.set_page_config(
    page_title=APP_TITLE,
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

PROCESSED_DIR = os.path.join(PROJECT_ROOT, "data", "processed")
MODEL_DIR = os.path.join(PROJECT_ROOT, "models")
AUDIT_LOG_PATH = os.path.join(PROJECT_ROOT, "logs", "audit_log.jsonl")


# ---------------------------------------------------------------------------
# Cached Data / Model / Security Service Loaders
# ---------------------------------------------------------------------------

@st.cache_data
def load_data():
    """Load preprocessed temporal splits and raw feature metadata snapshots."""
    X_train = np.load(os.path.join(PROCESSED_DIR, "X_train.npy"))
    X_val = np.load(os.path.join(PROCESSED_DIR, "X_val.npy"))
    X_test = np.load(os.path.join(PROCESSED_DIR, "X_test.npy"))
    y_train = np.load(os.path.join(PROCESSED_DIR, "y_train.npy"))
    y_val = np.load(os.path.join(PROCESSED_DIR, "y_val.npy"))
    y_test = np.load(os.path.join(PROCESSED_DIR, "y_test.npy"))

    with open(os.path.join(PROCESSED_DIR, "feature_names.txt"), "r", encoding="utf-8") as f:
        feature_names = f.read().splitlines()

    split_summary = {}
    summary_path = os.path.join(PROCESSED_DIR, "split_summary.json")
    if os.path.exists(summary_path):
        with open(summary_path, "r", encoding="utf-8") as f:
            split_summary = json.load(f)

    test_raw_path = os.path.join(PROCESSED_DIR, "test_raw_features.csv")
    test_raw_df = pd.read_csv(test_raw_path) if os.path.exists(test_raw_path) else pd.DataFrame()

    return X_train, X_val, X_test, y_train, y_val, y_test, feature_names, split_summary, test_raw_df


@st.cache_resource
def load_models():
    """Load trained model checkpoints and metrics summary."""
    models = {}
    model_files = ["logistic_regression", "random_forest", "xgboost", "lightgbm", "ensemble"]
    for model_file in model_files:
        model_path = os.path.join(MODEL_DIR, "models", f"{model_file}.pkl")
        if os.path.exists(model_path):
            try:
                model_dict = joblib.load(model_path)
                if "model" in model_dict:
                    models[model_file] = model_dict
            except Exception as e:
                print(f"Error loading {model_file}: {e}")

    metrics_summary = {}
    metrics_path = os.path.join(MODEL_DIR, "metrics_summary.json")
    if os.path.exists(metrics_path):
        with open(metrics_path, "r", encoding="utf-8") as f:
            metrics_summary = json.load(f)

    return models, metrics_summary


@st.cache_resource
def get_security_services():
    """Initialize shared prototype security services (audit logger, RBAC, 2FA, rate limiter)."""
    audit_logger = AuditLogger(AUDIT_LOG_PATH)
    rbac = RBACManager(audit_logger=audit_logger)
    tfa = TwoFactorSimulator(step_seconds=60, max_attempts=3, audit_logger=audit_logger)
    limiter = RateLimiter(limits=DEFAULT_RATE_LIMITS, audit_logger=audit_logger)
    return audit_logger, rbac, tfa, limiter


# ---------------------------------------------------------------------------
# Prediction & Explainability Helpers
# ---------------------------------------------------------------------------

def get_model_threshold(model_dict, default=0.5):
    if model_dict and "metadata" in model_dict and "threshold" in model_dict["metadata"]:
        return float(model_dict["metadata"]["threshold"])
    return float(default)


def predict_scores(model, X, model_dict=None):
    """Compute probabilities and binary predictions using validation-selected threshold."""
    threshold = get_model_threshold(model_dict)
    if isinstance(model, dict) and "models" in model:
        probs = np.zeros(X.shape[0], dtype=float)
        for m, w in zip(model["models"], model["weights"]):
            probs += float(w) * m.predict_proba(X)[:, 1]
    else:
        probs = model.predict_proba(X)[:, 1]
    preds = (probs >= threshold).astype(int)
    return preds, probs, threshold


def _get_shap_explainer(model_for_shap, X_bg):
    model_type = str(type(model_for_shap))
    if model_type.endswith("xgboost.sklearn.XGBClassifier'>") or model_type.endswith("lightgbm.sklearn.LGBMClassifier'>"):
        return shap.TreeExplainer(model_for_shap)
    if hasattr(model_for_shap, "predict_proba"):
        return shap.Explainer(model_for_shap.predict_proba, X_bg)
    return shap.Explainer(model_for_shap, X_bg)


def render_shap_waterfall(model, X_bg, transaction, figsize=(9, 4.5)):
    """Render a single-transaction SHAP waterfall handling binary & multi-output models."""
    model_for_shap = model["models"][0] if isinstance(model, dict) and "models" in model else model
    explainer = _get_shap_explainer(model_for_shap, X_bg)
    shap_values = explainer(transaction)
    sv = shap_values[0, :, 1] if len(shap_values.values.shape) == 3 else shap_values[0]
    fig, _ = plt.subplots(figsize=figsize)
    shap.plots.waterfall(sv, show=False)
    st.pyplot(fig)
    plt.close(fig)


def render_metrics_row(y_true, y_pred, y_pred_proba):
    col1, col2, col3, col4, col5, col6 = st.columns(6)
    col1.metric("Accuracy", f"{accuracy_score(y_true, y_pred):.4f}")
    col2.metric("Precision", f"{precision_score(y_true, y_pred, zero_division=0):.4f}")
    col3.metric("Recall", f"{recall_score(y_true, y_pred, zero_division=0):.4f}")
    col4.metric("F1 Score", f"{f1_score(y_true, y_pred, zero_division=0):.4f}")
    col5.metric("AUC-ROC", f"{roc_auc_score(y_true, y_pred_proba):.4f}")
    col6.metric("PR-AUC", f"{average_precision_score(y_true, y_pred_proba):.4f}")


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------

def page_home(X_train, X_val, X_test, y_train, y_val, y_test, split_summary, metrics_summary, test_raw_df):
    st.title(APP_TITLE)
    st.caption("Explainable AI + Hybrid Rules + Prototype RBI-Aligned Security Controls")
    st.info(RBI_COMPLIANCE_DISCLAIMER)

    st.markdown("""
    This prototype demonstrates a **leakage-free financial fraud detection pipeline** covering
    deposits, withdrawals, transfers, payments, and account behavior signals, combined with
    post-hoc explainability (**SHAP & LIME**), deterministic rules, and **RBI-aligned security
    controls (prototype only — not RBI-approved)**.
    """)

    # Temporal split overview
    st.subheader("Leakage-Free Temporal Data Split")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Train Split (60%)", f"{len(y_train):,}", f"{int(y_train.sum())} fraud ({y_train.mean():.2%})")
    c2.metric("Validation Split (20%)", f"{len(y_val):,}", f"{int(y_val.sum())} fraud ({y_val.mean():.2%})")
    c3.metric("Test Split (20%, Held-Out)", f"{len(y_test):,}", f"{int(y_test.sum())} fraud ({y_test.mean():.2%})")
    c4.metric("Causal Features", f"{X_train.shape[1]}", "Pre-tx only")

    if split_summary and "splits" in split_summary:
        rows = []
        for name, info in split_summary["splits"].items():
            rows.append({
                "Split": name.upper(),
                "Rows": info["rows"],
                "Fraud": info["fraud"],
                "Fraud Rate": f"{info['fraud_rate']:.2%}",
                "Start Time": info["start_time"],
                "End Time": info["end_time"],
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    # Validation vs Test Metrics Summary
    st.subheader("Validation vs. Held-Out Test Performance")
    if metrics_summary and "models" in metrics_summary:
        m_rows = []
        for name, info in metrics_summary["models"].items():
            vm = info["val_metrics"]
            tm = info["test_metrics"]
            m_rows.append({
                "Model": name,
                "Threshold (Val-Tuned)": round(info["threshold"], 4),
                "Val F1": round(vm["f1_score"], 4),
                "Val PR-AUC": round(vm["avg_precision"], 4),
                "Test Precision": round(tm["precision"], 4),
                "Test Recall": round(tm["recall"], 4),
                "Test F1": round(tm["f1_score"], 4),
                "Test AUC-ROC": round(tm["auc_roc"], 4),
                "Test PR-AUC": round(tm["avg_precision"], 4),
            })
        st.dataframe(pd.DataFrame(m_rows), use_container_width=True, hide_index=True)
        st.caption(
            "All decision thresholds, Optuna hyperparameters, and ensemble weights were selected "
            "strictly on the **validation** split and evaluated once on the held-out **test** split."
        )
    else:
        st.warning("No `models/metrics_summary.json` found. Run `src/models/train_model.py` first.")

    # Class & Transaction Type Distributions
    st.subheader("Dataset Distributions")
    col1, col2 = st.columns(2)
    with col1:
        dist_df = pd.DataFrame({
            "Split": ["Train", "Train", "Val", "Val", "Test", "Test"],
            "Class": ["Normal", "Fraud"] * 3,
            "Count": [
                int((y_train == 0).sum()), int((y_train == 1).sum()),
                int((y_val == 0).sum()), int((y_val == 1).sum()),
                int((y_test == 0).sum()), int((y_test == 1).sum()),
            ],
        })
        st.plotly_chart(px.bar(dist_df, x="Split", y="Count", color="Class", barmode="group", title="Class Distribution by Temporal Split"), use_container_width=True)
    with col2:
        if not test_raw_df.empty and "transaction_type" in test_raw_df.columns:
            tx_counts = test_raw_df["transaction_type"].value_counts().reset_index()
            tx_counts.columns = ["Transaction Type", "Count"]
            st.plotly_chart(px.bar(tx_counts, x="Transaction Type", y="Count", title="Test Window Deposit / Withdrawal / Transfer Mix"), use_container_width=True)


def page_model_performance(X_test, y_test, feature_names, models, metrics_summary, actor_user, role, rbac):
    st.title("Model Performance (Validation-Tuned, Held-Out Test Evaluation)")
    allowed, msg = rbac.check_access(actor_user, role, "view_model_metrics", "model_performance", st.session_state.get("mfa_verified", False))
    if not allowed:
        st.error(msg)
        return

    model_name = st.selectbox("Select Model", list(models.keys()))
    model_dict = models[model_name]
    model = model_dict["model"]

    y_pred, y_pred_proba, threshold = predict_scores(model, X_test, model_dict)
    st.info(f"Using **validation-selected threshold**: `{threshold:.4f}` (test set was never used to choose thresholds or ensemble weights).")
    if model_name == "ensemble" and "weights" in model_dict.get("metadata", {}):
        weights = [round(w, 2) for w in model_dict["metadata"]["weights"]]
        members = model_dict["metadata"].get("member_models", ["random_forest", "xgboost", "lightgbm"])
        st.caption(f"Ensemble weights (tuned on validation PR-AUC): {dict(zip(members, weights))}")

    st.subheader("Held-Out Test Metrics")
    render_metrics_row(y_test, y_pred, y_pred_proba)

    if model_name in metrics_summary.get("models", {}):
        vm = metrics_summary["models"][model_name]["val_metrics"]
        tm = metrics_summary["models"][model_name]["test_metrics"]
        cmp_df = pd.DataFrame([
            {"Split": "Validation (Tuning)", "Accuracy": vm["accuracy"], "Precision": vm["precision"], "Recall": vm["recall"], "F1": vm["f1_score"], "AUC-ROC": vm["auc_roc"], "PR-AUC": vm["avg_precision"]},
            {"Split": "Test (Held-Out)", "Accuracy": tm["accuracy"], "Precision": tm["precision"], "Recall": tm["recall"], "F1": tm["f1_score"], "AUC-ROC": tm["auc_roc"], "PR-AUC": tm["avg_precision"]},
        ])
        st.dataframe(cmp_df, use_container_width=True, hide_index=True)

    st.subheader("Confusion Matrix (Test Set)")
    st.plotly_chart(create_interactive_confusion_matrix(y_test, y_pred, model_name), use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(create_interactive_roc_curve(y_test, y_pred_proba, model_name), use_container_width=True)
    with col2:
        st.plotly_chart(create_interactive_precision_recall_curve(y_test, y_pred_proba, model_name), use_container_width=True)

    st.subheader("Feature Importance")
    target_model = model["models"][0] if isinstance(model, dict) and "models" in model else model
    label_suffix = f"{model_name} (first member)" if isinstance(model, dict) and "models" in model else model_name
    if hasattr(target_model, "feature_importances_"):
        st.plotly_chart(create_interactive_feature_importance(feature_names, target_model.feature_importances_, label_suffix), use_container_width=True)
    elif hasattr(target_model, "coef_"):
        st.plotly_chart(create_interactive_feature_importance(feature_names, np.abs(target_model.coef_[0]), label_suffix), use_container_width=True)

    st.subheader("SHAP Global Summary (Sample of 100 Test Rows)")
    if st.button("Generate SHAP Summary"):
        with st.spinner("Computing SHAP summary..."):
            try:
                sample_idx = np.random.default_rng(42).choice(X_test.shape[0], min(100, X_test.shape[0]), replace=False)
                X_sample = X_test[sample_idx]
                explainer = _get_shap_explainer(target_model, X_sample[:15])
                sv = explainer(X_sample)
                sv_plot = sv[:, :, 1] if len(sv.values.shape) == 3 else sv
                fig, _ = plt.subplots(figsize=(10, 7))
                shap.summary_plot(sv_plot, X_sample, feature_names=feature_names, show=False)
                st.pyplot(fig)
                plt.close(fig)
            except Exception as e:
                st.error(f"Could not generate SHAP summary: {e}")


def page_transaction_explanation(X_test, y_test, feature_names, models, test_raw_df, actor_user, role, rbac, limiter):
    st.title("Transaction Explanation (SHAP, LIME & Hybrid Rules)")
    mfa_ok = st.session_state.get("mfa_verified", False)
    allowed, msg = rbac.check_access(actor_user, role, "view_explanations", "transaction_explanation", mfa_ok)
    if not allowed:
        st.error(msg)
        st.info("Switch role to `ANALYST`, `COMPLIANCE_OFFICER`, or `ADMIN` in the sidebar to inspect explanations.")
        return

    model_name = st.selectbox("Select Model", list(models.keys()))
    model_dict = models[model_name]
    model = model_dict["model"]

    y_pred, y_pred_proba, threshold = predict_scores(model, X_test, model_dict)
    st.caption(f"Validation-selected threshold: `{threshold:.4f}`")

    categories = {
        "Fraudulent (True Positive)": np.where((y_test == 1) & (y_pred == 1))[0],
        "Normal (True Negative)": np.where((y_test == 0) & (y_pred == 0))[0],
        "False Alarm (False Positive)": np.where((y_test == 0) & (y_pred == 1))[0],
        "Missed Fraud (False Negative)": np.where((y_test == 1) & (y_pred == 0))[0],
    }
    tx_group = st.selectbox("Select Transaction Type", list(categories.keys()))
    idxs = categories[tx_group]
    if len(idxs) == 0:
        st.warning(f"No transactions found in category '{tx_group}'.")
        return

    tx_idx = int(st.selectbox("Select Transaction Index (Test Split)", idxs))
    ok_rate, rate_info = limiter.allow(actor_user, "scoring_query", role)
    if not ok_rate:
        st.error(f"Rate limit exceeded for scoring queries. Retry in {rate_info['retry_after_seconds']}s.")
        return

    # Reveal PII only when RBAC + 2FA permit
    can_unmask = rbac.has_permission(role, "view_unmasked_pii") and mfa_ok
    reveal_toggle = st.checkbox(
        "Reveal unmasked account & balance (requires COMPLIANCE_OFFICER/ADMIN + verified 2FA simulation)",
        value=False,
        disabled=not can_unmask,
    )

    prob = float(y_pred_proba[tx_idx])
    pred = int(y_pred[tx_idx])
    actual = int(y_test[tx_idx])

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("ML Prediction")
        if pred == 1:
            st.error(f"Flagged as FRAUD (prob={prob:.4f}, threshold={threshold:.4f})")
        else:
            st.success(f"Classified as NORMAL (prob={prob:.4f}, threshold={threshold:.4f})")
        st.write(f"**Actual Label:** {'Fraud' if actual == 1 else 'Normal'}")

    with col2:
        st.subheader("Hybrid Rule Engine Verdict")
        if not test_raw_df.empty and tx_idx < len(test_raw_df):
            raw_row = test_raw_df.iloc[tx_idx].to_dict()
            rule_res = evaluate_transaction_rules(raw_row, prob, threshold)
            st.write(f"**Composite Risk Score:** `{rule_res['risk_score']}/100` (`{rule_res['risk_level']}`)")
            st.write(f"**Recommended Action:** `{rule_res['recommended_action']}`")
            st.write(f"**Triggered Rules:** {', '.join(rule_res['triggered_rules']) if rule_res['triggered_rules'] else 'None'}")
        else:
            st.info("Raw metadata unavailable for rule evaluation.")

    # Transaction details (masked by default)
    if not test_raw_df.empty and tx_idx < len(test_raw_df):
        st.subheader("Transaction Details (Masked by Default)")
        one_df = test_raw_df.iloc[[tx_idx]][
            [c for c in ["tx_id", "trans_date_trans_time", "cc_num", "transaction_type", "channel", "merchant", "category", "amt", "balance_before", "balance_drain_ratio", "tx_count_1h", "tx_count_24h"] if c in test_raw_df.columns]
        ]
        st.dataframe(mask_dataframe(one_df, reveal_sensitive=reveal_toggle), use_container_width=True, hide_index=True)

    # SHAP & LIME
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("SHAP Local Waterfall")
        try:
            render_shap_waterfall(model, X_test[:50], X_test[tx_idx : tx_idx + 1])
        except Exception as e:
            st.warning(f"SHAP explanation error: {e}")

    with c2:
        st.subheader("LIME Local Explanation")
        try:
            model_for_lime = model["models"][0] if isinstance(model, dict) and "models" in model else model
            lime_exp = lime.lime_tabular.LimeTabularExplainer(
                X_test, feature_names=feature_names, class_names=["Normal", "Fraud"], mode="classification"
            )
            exp = lime_exp.explain_instance(X_test[tx_idx], model_for_lime.predict_proba, num_features=10)
            fig = exp.as_pyplot_figure()
            st.pyplot(fig)
            plt.close(fig)
        except Exception as e:
            st.warning(f"LIME explanation error: {e}")


def page_monitoring_prototype(X_test, y_test, models, test_raw_df, actor_user, role, rbac, limiter):
    st.title("Monitoring Prototype (Held-Out Test Replay)")
    st.warning(
        "**Prototype Notice — NOT Live Monitoring:** This page replays chronological records "
        "from the held-out **test split** to demonstrate alert triage, masking, and hybrid "
        "ML + rule scoring. It is NOT connected to a live banking or payment switch."
    )

    mfa_ok = st.session_state.get("mfa_verified", False)
    allowed, msg = rbac.check_access(actor_user, role, "view_masked_transactions", "monitoring_prototype", mfa_ok)
    if not allowed:
        st.error(msg)
        return

    model_name = st.selectbox("Select Model", list(models.keys()))
    model_dict = models[model_name]
    model = model_dict["model"]

    batch_size = st.slider("Replay Window Size (most recent N test transactions)", 20, min(200, len(X_test)), 50)
    start_pos = st.slider("Replay Window Start Offset", 0, max(0, len(X_test) - batch_size), max(0, len(X_test) - batch_size))
    end_pos = start_pos + batch_size

    ok_rate, rate_info = limiter.allow(actor_user, "scoring_query", role)
    if not ok_rate:
        st.error(f"Scoring query rate limit reached. Retry in {rate_info['retry_after_seconds']}s.")
        return

    X_slice = X_test[start_pos:end_pos]
    y_slice = y_test[start_pos:end_pos]
    y_pred, y_proba, threshold = predict_scores(model, X_slice, model_dict)

    if not test_raw_df.empty:
        raw_slice = test_raw_df.iloc[start_pos:end_pos].reset_index(drop=True)
        rules_df = evaluate_batch_rules(raw_slice, y_proba, threshold)
        can_unmask = rbac.has_permission(role, "view_unmasked_pii") and mfa_ok
        display_df = pd.DataFrame({
            "TX ID": raw_slice["tx_id"] if "tx_id" in raw_slice.columns else range(start_pos, end_pos),
            "Timestamp": raw_slice["trans_date_trans_time"] if "trans_date_trans_time" in raw_slice.columns else "",
            "Account": raw_slice["cc_num"].map(lambda x: x if can_unmask else mask_account(x)) if "cc_num" in raw_slice.columns else "****",
            "Type": raw_slice["transaction_type"] if "transaction_type" in raw_slice.columns else "",
            "Channel": raw_slice["channel"] if "channel" in raw_slice.columns else "",
            "Amount": raw_slice["amt"] if "amt" in raw_slice.columns else 0.0,
            "Actual": ["Fraud" if y == 1 else "Normal" for y in y_slice],
            "ML Prob": np.round(y_proba, 4),
            "Risk Score": rules_df["risk_score"],
            "Risk Level": rules_df["risk_level"],
            "Action": rules_df["recommended_action"],
            "Triggered Rules": rules_df["triggered_rules_str"],
        })
    else:
        rules_df = pd.DataFrame()
        display_df = pd.DataFrame({
            "Test Index": range(start_pos, end_pos),
            "Actual": ["Fraud" if y == 1 else "Normal" for y in y_slice],
            "ML Prob": np.round(y_proba, 4),
            "ML Pred": ["Fraud" if y == 1 else "Normal" for y in y_pred],
        })

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Replayed Transactions", len(display_df))
    c2.metric("ML Alerts", int((y_pred == 1).sum()), f"thr={threshold:.3f}")
    c3.metric("High/Critical Risk", int(rules_df["risk_level"].isin(["HIGH", "CRITICAL"]).sum()) if not rules_df.empty else 0)
    c4.metric("Actual Fraud in Window", int(y_slice.sum()))

    st.dataframe(display_df, use_container_width=True, hide_index=True)

    # Prototype replay trend using REAL held-out test window data (no synthetic random trend)
    if not test_raw_df.empty and "trans_date_trans_time" in test_raw_df.columns:
        st.subheader("Held-Out Test Window Fraud Rate (Replay Data)")
        trend_df = test_raw_df[["trans_date_trans_time", "isFraud"]].copy()
        trend_df["date"] = pd.to_datetime(trend_df["trans_date_trans_time"]).dt.date
        daily = trend_df.groupby("date")["isFraud"].agg(["mean", "count", "sum"]).reset_index()
        daily.columns = ["Date", "Fraud Rate", "Transactions", "Fraud Count"]
        fig = px.line(daily, x="Date", y="Fraud Rate", markers=True, title="Historical Test-Split Daily Fraud Rate (Prototype Replay — Not Live)")
        st.plotly_chart(fig, use_container_width=True)

    # Alerts expander (capped to top 5 highest risk for speed)
    if not rules_df.empty:
        alerts = rules_df[rules_df["risk_level"].isin(["HIGH", "CRITICAL"])].sort_values("risk_score", ascending=False).head(5)
        st.subheader(f"Top Flagged Prototype Alerts ({len(alerts)} shown)")
        for local_idx, alert in alerts.iterrows():
            global_idx = start_pos + int(local_idx)
            with st.expander(f"Alert: Test Index {global_idx} | Score {alert['risk_score']} ({alert['risk_level']}) | Action: {alert['recommended_action']}"):
                col1, col2 = st.columns([1, 2])
                with col1:
                    st.write(f"**ML Probability:** `{alert['ml_probability']:.4f}`")
                    st.write(f"**Actual Label:** `{'Fraud' if y_slice[int(local_idx)] == 1 else 'Normal'}`")
                    st.write(f"**Triggered Rules:** {alert['triggered_rules_str']}")
                with col2:
                    try:
                        render_shap_waterfall(model, X_test[:20], X_test[global_idx : global_idx + 1], figsize=(8, 3.8))
                    except Exception as e:
                        st.warning(f"SHAP unavailable: {e}")


def page_rbi_security(test_raw_df, X_test, models, actor_user, role, audit_logger, rbac, tfa, limiter):
    st.title("RBI Security & Compliance Monitoring")
    st.warning(RBI_COMPLIANCE_DISCLAIMER)

    mfa_ok = st.session_state.get("mfa_verified", False)
    tab_2fa, tab_rbac, tab_mask, tab_rate, tab_audit, tab_rules = st.tabs([
        "2FA Simulation",
        "RBAC Access Control",
        "Data Masking",
        "Rate Limits",
        "Audit Logs & Integrity",
        "Hybrid Fraud Rules",
    ])

    # 1. 2FA Simulation
    with tab_2fa:
        st.subheader("Step-Up 2FA Simulation (Prototype TOTP)")
        st.caption("Local HMAC-SHA256 6-digit OTP simulator with expiry, single-use replay prevention, and 3-attempt lockout. No external SMS/email gateway is connected.")
        if mfa_ok:
            st.success(f"Step-up 2FA is currently **VERIFIED** for `{actor_user}` (prototype session).")
            if st.button("Reset 2FA Session"):
                st.session_state["mfa_verified"] = False
                audit_logger.log_event(actor_user, role, "2fa_session_reset", "auth_simulator", "SUCCESS")
                st.rerun()
        else:
            st.info("Step-up 2FA is **NOT verified** in this session.")

        if st.button("Generate Simulated OTP Challenge"):
            ch = tfa.generate_challenge(actor_user, role)
            if ch.get("locked"):
                st.error(f"Account locked. Retry in {ch['retry_after_seconds']}s.")
            else:
                st.session_state["demo_otp_info"] = ch

        otp_info = st.session_state.get("demo_otp_info")
        if otp_info:
            st.code(f"Simulated OTP (demo only): {otp_info['code']}  |  Window remaining: ~{otp_info['expires_in_seconds']}s")

        otp_input = st.text_input("Enter 6-digit OTP", max_chars=6, key="rbi_otp_input")
        if st.button("Verify Simulated OTP"):
            ok_rl, rl_info = limiter.allow(actor_user, "2fa_verify", role)
            if not ok_rl:
                st.error(f"2FA rate limit exceeded. Retry in {rl_info['retry_after_seconds']}s.")
            else:
                ok_otp, msg_otp = tfa.verify_code(actor_user, otp_input, role)
                if ok_otp:
                    st.session_state["mfa_verified"] = True
                    st.success(msg_otp)
                else:
                    st.error(msg_otp)

    # 2. RBAC
    with tab_rbac:
        st.subheader("Role-Based Access Control (RBAC) Matrix")
        all_perms = sorted({p for plist in PERMISSIONS.values() for p in plist})
        matrix = []
        for perm in all_perms:
            row = {"Permission": perm}
            for r in Role:
                row[r.value] = "✅" if perm in PERMISSIONS[r.value] else "—"
            matrix.append(row)
        st.dataframe(pd.DataFrame(matrix), use_container_width=True, hide_index=True)

        st.markdown("**Test Access Enforcement (logged to Audit Trail):**")
        test_action = st.selectbox("Action to test as current role", all_perms, key="rbac_test_action")
        if st.button("Check Permission"):
            ok, msg = rbac.check_access(actor_user, role, test_action, "rbac_tester", mfa_ok)
            if ok:
                st.success(msg)
            else:
                st.error(msg)

    # 3. Data Masking
    with tab_mask:
        st.subheader("PII & Account Data Masking")
        if test_raw_df.empty:
            st.info("Run preprocessing to preview transaction masking.")
        else:
            sample = test_raw_df.head(10)[
                [c for c in ["tx_id", "trans_date_trans_time", "cc_num", "transaction_type", "channel", "amt", "balance_before", "balance_after"] if c in test_raw_df.columns]
            ]
            st.markdown("**Default Masked View (Least Privilege):**")
            st.dataframe(mask_dataframe(sample, reveal_sensitive=False), use_container_width=True, hide_index=True)

            if st.button("Request Unmasked View (Requires Role + 2FA + Rate Limit)"):
                ok_perm, msg_perm = rbac.check_access(actor_user, role, "view_unmasked_pii", "masking_preview", mfa_ok)
                if not ok_perm:
                    st.error(msg_perm)
                else:
                    ok_rl, rl_info = limiter.allow(actor_user, "unmasked_pii_lookup", role)
                    if not ok_rl:
                        st.error(f"Unmasked lookup rate limit exceeded. Retry in {rl_info['retry_after_seconds']}s.")
                    else:
                        st.success("Unmasked view authorized (logged to tamper-evident audit trail).")
                        st.dataframe(sample, use_container_width=True, hide_index=True)

    # 4. Rate Limiting
    with tab_rate:
        st.subheader("Sliding-Window Rate Limiter")
        st.dataframe(pd.DataFrame(limiter.status(actor_user)), use_container_width=True, hide_index=True)
        burst_action = st.selectbox("Select action to simulate burst", list(DEFAULT_RATE_LIMITS.keys()), key="rl_burst_action")
        if st.button("Send 1 Test Request"):
            ok_rl, info = limiter.allow(actor_user, burst_action, role)
            if ok_rl:
                st.success(f"Allowed ({info['used']}/{info['limit']} used in {info['window_seconds']}s window).")
            else:
                st.error(f"RATE_LIMITED! Retry after {info['retry_after_seconds']}s (logged to audit trail).")

    # 5. Audit Log & Integrity
    with tab_audit:
        st.subheader("Tamper-Evident Hash-Chained Audit Log")
        col1, col2 = st.columns(2)
        with col1:
            if st.button("Verify Hash Chain Integrity"):
                ok_int, cnt, msg_int = audit_logger.verify_integrity()
                if ok_int:
                    st.success(f"{msg_int}")
                else:
                    st.error(f"TAMPER DETECTED: {msg_int}")
        with col2:
            if st.button("Check Export Permission (RBAC + 2FA)"):
                ok_exp, msg_exp = rbac.check_access(actor_user, role, "export_audit_logs", "audit_log.jsonl", mfa_ok)
                if not ok_exp:
                    st.error(msg_exp)
                else:
                    ok_rl, rl_info = limiter.allow(actor_user, "audit_export", role)
                    if not ok_rl:
                        st.error(f"Export rate limit exceeded. Retry in {rl_info['retry_after_seconds']}s.")
                    else:
                        raw_jsonl = "\n".join(json.dumps(r) for r in audit_logger.read_logs(500))
                        st.download_button("Download Audit Log JSONL", raw_jsonl, file_name="audit_log_export.jsonl", mime="application/json")

        logs = audit_logger.read_logs(limit=150)
        if logs:
            logs_df = pd.DataFrame(reversed(logs))
            show_cols = [c for c in ["timestamp_utc", "actor_user", "actor_role", "action", "resource", "status", "prev_hash", "entry_hash"] if c in logs_df.columns]
            st.dataframe(logs_df[show_cols], use_container_width=True, hide_index=True)
        else:
            st.info("No audit log entries recorded yet.")

    # 6. Hybrid Rules Summary
    with tab_rules:
        st.subheader("Pre-Transaction Hybrid Fraud Rules")
        rule_rows = [{"Rule ID": rid, "Description": info["description"], "Weight": info["weight"]} for rid, info in RULE_DEFINITIONS.items()]
        st.dataframe(pd.DataFrame(rule_rows), use_container_width=True, hide_index=True)

        if not test_raw_df.empty and "ensemble" in models:
            m_dict = models["ensemble"]
            _, probs, thr = predict_scores(m_dict["model"], X_test, m_dict)
            bdf = evaluate_batch_rules(test_raw_df.reset_index(drop=True), probs, thr)
            counts = bdf["risk_level"].value_counts().reset_index()
            counts.columns = ["Risk Level", "Count"]
            st.plotly_chart(px.bar(counts, x="Risk Level", y="Count", title="Risk Level Breakdown on Held-Out Test Split (Ensemble + Rules)"), use_container_width=True)


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------

def main():
    audit_logger, rbac, tfa, limiter = get_security_services()

    st.sidebar.title("🛡️ Secure Fraud System")
    st.sidebar.caption("Prototype (Not RBI-Approved)")

    # Simulated Session Identity & RBAC Role
    with st.sidebar.expander("Session & Role (Prototype RBAC)", expanded=True):
        actor_user = st.text_input("Operator ID", value="demo_operator", key="actor_user_input")
        role = st.selectbox("Active Role", [r.value for r in Role], index=3, key="active_role_select")
        mfa_state = st.session_state.get("mfa_verified", False)
        st.caption(f"2FA Simulation: {'✅ Verified' if mfa_state else '⚠️ Pending (required for sensitive actions)'}")

    # Load data & models automatically (with manual refresh option)
    try:
        X_train, X_val, X_test, y_train, y_val, y_test, feature_names, split_summary, test_raw_df = load_data()
        models, metrics_summary = load_models()
    except Exception as e:
        st.error(f"Failed to load processed data or models. Run `src/data/preprocess.py` and `src/models/train_model.py` first. Error: {e}")
        return

    with st.sidebar.expander("Artifacts Status", expanded=False):
        st.write(f"Train/Val/Test: `{len(y_train)}` / `{len(y_val)}` / `{len(y_test)}`")
        st.write(f"Models Loaded: `{len(models)}`")
        if st.button("Reload Cache"):
            st.cache_data.clear()
            st.cache_resource.clear()
            st.rerun()

    page = st.sidebar.selectbox(
        "Navigation",
        [
            "Home",
            "Model Performance",
            "Transaction Explanation",
            "Monitoring Prototype (Replay)",
            "RBI Security & Compliance Monitoring",
        ],
    )

    if page == "Home":
        page_home(X_train, X_val, X_test, y_train, y_val, y_test, split_summary, metrics_summary, test_raw_df)
    elif page == "Model Performance":
        page_model_performance(X_test, y_test, feature_names, models, metrics_summary, actor_user, role, rbac)
    elif page == "Transaction Explanation":
        page_transaction_explanation(X_test, y_test, feature_names, models, test_raw_df, actor_user, role, rbac, limiter)
    elif page == "Monitoring Prototype (Replay)":
        page_monitoring_prototype(X_test, y_test, models, test_raw_df, actor_user, role, rbac, limiter)
    elif page == "RBI Security & Compliance Monitoring":
        page_rbi_security(test_raw_df, X_test, models, actor_user, role, audit_logger, rbac, tfa, limiter)


if __name__ == "__main__":
    main()
