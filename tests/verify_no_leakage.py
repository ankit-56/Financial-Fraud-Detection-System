"""
Automated data-leakage verification suite for the
Secure Financial Transaction Fraud Detection and Monitoring System.

Verifies:
1. Causality: mutating future transactions' amounts, balances, types, and labels
   causes ZERO change to any earlier row's engineered features.
2. Column exclusion: `isFraud`, `balance_after`, `tx_id`, `cc_num`, and raw
   timestamp are strictly excluded from `feature_names.txt`.
3. Temporal separation: train.end_time <= val.start_time and val.end_time <= test.start_time.
4. No duplicate-key merge inflation: processed split row counts sum to raw CSV row count.
"""

import json
import os
import sys
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE_DIR, "src"))

from features.behavior_features import EXCLUDED_FEATURE_COLUMNS, engineer_behavior_features


def test_causal_feature_engineering():
    raw_path = os.path.join(BASE_DIR, "Synthetic_Financial_datasets_log.csv")
    df = pd.read_csv(raw_path).head(600).copy()

    # Baseline causal features
    feat_base = engineer_behavior_features(df)
    cutoff = 300

    # Mutate ALL future rows [cutoff:] aggressively (amounts, types, balances, merchants, labels)
    df_mut = df.copy()
    df_mut["trans_date_trans_time"] = pd.to_datetime(df_mut["trans_date_trans_time"])
    df_mut = df_mut.sort_values(["trans_date_trans_time", "tx_id"], kind="mergesort").reset_index(drop=True)
    df_mut.loc[cutoff:, "amt"] = 999999.99
    df_mut.loc[cutoff:, "balance_before"] = 5000000.0
    df_mut.loc[cutoff:, "balance_after"] = 123456.0
    df_mut.loc[cutoff:, "transaction_type"] = "deposit"
    df_mut.loc[cutoff:, "merchant"] = "merchant_future_leak"
    df_mut.loc[cutoff:, "category"] = "future_leak_cat"
    df_mut.loc[cutoff:, "channel"] = "FUTURE_CH"
    df_mut.loc[cutoff:, "isFraud"] = 1 - df_mut.loc[cutoff:, "isFraud"]

    feat_mut = engineer_behavior_features(df_mut)

    numeric_cols = [c for c in feat_base.columns if pd.api.types.is_numeric_dtype(feat_base[c]) and c not in EXCLUDED_FEATURE_COLUMNS]
    diffs = []
    for col in numeric_cols:
        a = feat_base[col].iloc[:cutoff].to_numpy(dtype=float)
        b = feat_mut[col].iloc[:cutoff].to_numpy(dtype=float)
        max_diff = float(np.max(np.abs(a - b)))
        if max_diff > 1e-12:
            diffs.append((col, max_diff))

    assert not diffs, f"LEAKAGE DETECTED in earlier rows when mutating future rows: {diffs}"
    assert len(feat_base) == len(df), f"Row count mismatch: {len(feat_base)} vs {len(df)}"
    print(f"[PASS] Causal invariance check: {len(numeric_cols)} features unchanged on rows [0:{cutoff}) after mutating future rows.")


def test_processed_artifacts():
    raw_path = os.path.join(BASE_DIR, "Synthetic_Financial_datasets_log.csv")
    proc_dir = os.path.join(BASE_DIR, "data", "processed")

    raw_df = pd.read_csv(raw_path)
    with open(os.path.join(proc_dir, "feature_names.txt"), "r", encoding="utf-8") as f:
        feature_names = f.read().splitlines()

    with open(os.path.join(proc_dir, "split_summary.json"), "r", encoding="utf-8") as f:
        summary = json.load(f)

    # Check excluded columns never appear in model features
    forbidden = set(EXCLUDED_FEATURE_COLUMNS)
    overlap = forbidden.intersection(feature_names)
    assert not overlap, f"Forbidden columns present in feature_names.txt: {overlap}"
    print(f"[PASS] No forbidden/post-tx columns in {len(feature_names)} model features.")

    # Check shapes and no row inflation
    X_train = np.load(os.path.join(proc_dir, "X_train.npy"))
    X_val = np.load(os.path.join(proc_dir, "X_val.npy"))
    X_test = np.load(os.path.join(proc_dir, "X_test.npy"))

    assert X_train.shape[1] == X_val.shape[1] == X_test.shape[1] == len(feature_names), (
        "Feature count mismatch across splits and feature_names.txt"
    )
    total = X_train.shape[0] + X_val.shape[0] + X_test.shape[0]
    assert total == len(raw_df), f"Row count mismatch: split sum {total} vs raw {len(raw_df)}"
    print(f"[PASS] Row counts match raw dataset exactly: {X_train.shape[0]} + {X_val.shape[0]} + {X_test.shape[0]} = {total}.")

    # Check strict temporal ordering
    tr_end = pd.to_datetime(summary["splits"]["train"]["end_time"])
    va_start = pd.to_datetime(summary["splits"]["val"]["start_time"])
    va_end = pd.to_datetime(summary["splits"]["val"]["end_time"])
    te_start = pd.to_datetime(summary["splits"]["test"]["start_time"])

    assert tr_end <= va_start, f"Train overlaps val: {tr_end} > {va_start}"
    assert va_end <= te_start, f"Val overlaps test: {va_end} > {te_start}"
    print(f"[PASS] Strict temporal ordering verified: train ({tr_end}) <= val ({va_start}..{va_end}) <= test ({te_start}).")

    # Check no NaN / Inf in matrices
    for name, arr in [("X_train", X_train), ("X_val", X_val), ("X_test", X_test)]:
        assert np.all(np.isfinite(arr)), f"Non-finite values found in {name}"
    print("[PASS] All processed feature matrices are finite (no NaN/Inf).")


if __name__ == "__main__":
    test_causal_feature_engineering()
    test_processed_artifacts()
    print("ALL LEAKAGE CHECKS PASSED.")
