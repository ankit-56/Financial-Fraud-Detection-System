# Secure Financial Transaction Fraud Detection and Monitoring System — Dashboard

Interactive Streamlit interface for leakage-free fraud detection, hybrid rules, SHAP/LIME explainability, prototype replay monitoring, and **RBI-aligned security controls (prototype only — NOT approved or certified by the Reserve Bank of India)**.

## Running the Dashboard

```bash
streamlit run dashboard/app.py
```

## Pages

1. **Home**: Temporal train/validation/test split summary, honest validation vs. held-out test metrics (`models/metrics_summary.json`), and deposit/withdrawal distributions.
2. **Model Performance**: Test-set evaluation using **validation-selected thresholds & ensemble weights**, confusion matrix, ROC/PR curves, feature importance, and SHAP summary.
3. **Transaction Explanation**: Individual SHAP waterfall, LIME plot, **hybrid rule engine verdict (`R01`–`R06`)**, and RBAC + 2FA-gated PII masking.
4. **Monitoring Prototype (Replay)**: Explicitly labeled **prototype replay** of held-out test transactions (NOT a live banking feed).
5. **RBI Security & Compliance Monitoring**:
   - **2FA Simulation** (local HMAC-SHA256 6-digit OTP with replay protection and lockout)
   - **RBAC** role-permission matrix & live enforcement tester
   - **Data Masking** preview (account IDs & balances masked by default)
   - **Rate Limiting** sliding-window quota monitor
   - **Tamper-Evident Audit Logs** (SHA-256 hash-chained JSONL with integrity verifier)
   - **Hybrid Fraud Rules** breakdown

## Disclaimer

This dashboard implements illustrative, educational security controls aligned with common banking cyber-security principles. It is **NOT** approved, audited, or certified by the Reserve Bank of India (RBI).
