"""
Leakage-free data preprocessing module for the
Secure Financial Transaction Fraud Detection and Monitoring System.

Key guarantees:
1. Chronological sorting with NO duplicate-key merge row inflation.
2. Strictly causal (pre-transaction only) deposit/withdrawal and account behavior features.
3. Temporal Train / Validation / Test split (60% / 20% / 20%) ordered in time.
4. TargetEncoder and StandardScaler fit ONLY on training split.
5. `feature_names.txt` matches the exact ColumnTransformer output column order.
"""

import json
import os
import sys
import joblib
import numpy as np
import pandas as pd
import category_encoders as ce
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Allow importing behavior_features whether run as script or package module
SRC_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from features.behavior_features import (
    EXCLUDED_FEATURE_COLUMNS,
    engineer_behavior_features,
)


def load_data(file_path):
    """Load the financial dataset from CSV file."""
    print(f"Loading data from {file_path}...")
    return pd.read_csv(file_path)


def analyze_data(df):
    """Analyze the dataset and print basic statistics."""
    print("Analyzing data...")
    print(f"Dataset shape: {df.shape}")

    missing_values = df.isnull().sum()
    print(f"Missing values:\n{missing_values[missing_values > 0]}")

    fraud_ratio = None
    if "isFraud" in df.columns:
        fraud_count = int(df["isFraud"].sum())
        total_count = len(df)
        fraud_ratio = fraud_count / total_count if total_count > 0 else 0.0
        print(f"Fraud transactions: {fraud_count} ({fraud_ratio:.4%})")
        print(f"Normal transactions: {total_count - fraud_count} ({1 - fraud_ratio:.4%})")

    if "transaction_type" in df.columns:
        print("Transaction types:")
        print(df["transaction_type"].value_counts().to_dict())

    print("Data types:")
    print(df.dtypes)

    return {
        "shape": df.shape,
        "missing_values": missing_values.to_dict(),
        "fraud_ratio": fraud_ratio,
        "dtypes": df.dtypes.astype(str).to_dict(),
    }


def clean_data(df):
    """Clean missing values and parse timestamps without modifying raw input."""
    print("Cleaning data...")
    df_cleaned = df.copy()

    for column in df_cleaned.columns:
        if pd.api.types.is_numeric_dtype(df_cleaned[column]):
            df_cleaned[column] = df_cleaned[column].fillna(df_cleaned[column].median())
        else:
            mode_vals = df_cleaned[column].mode()
            if len(mode_vals) > 0:
                df_cleaned[column] = df_cleaned[column].fillna(mode_vals[0])

    if "trans_date_trans_time" in df_cleaned.columns:
        df_cleaned["trans_date_trans_time"] = pd.to_datetime(df_cleaned["trans_date_trans_time"])

    return df_cleaned


def engineer_features(df):
    """Compute strictly pre-transaction deposit/withdrawal and behavior features."""
    print("Engineering strictly causal (pre-transaction) behavior features...")
    return engineer_behavior_features(df)


def prepare_features_targets(df, target_col="isFraud"):
    """Separate model features and target, excluding IDs, raw timestamps, and post-tx state."""
    print("Preparing features and target...")
    exclude_set = set(EXCLUDED_FEATURE_COLUMNS) | {target_col}
    feature_cols = [col for col in df.columns if col not in exclude_set]

    X = df[feature_cols].copy()
    y = df[target_col].astype(int).copy()

    categorical_cols = [col for col in X.columns if not pd.api.types.is_numeric_dtype(X[col])]
    numerical_cols = [col for col in X.columns if pd.api.types.is_numeric_dtype(X[col])]

    return X, y, categorical_cols, numerical_cols


def temporal_train_val_test_split(df_featured, train_ratio=0.60, val_ratio=0.20):
    """
    Split chronologically ordered transactions into strictly non-overlapping
    temporal Train / Validation / Test slices:
        train: [0 : train_end)
        val:   [train_end : val_end)
        test:  [val_end : n)
    """
    n = len(df_featured)
    train_end = int(round(n * train_ratio))
    val_end = int(round(n * (train_ratio + val_ratio)))

    train_idx = np.arange(0, train_end)
    val_idx = np.arange(train_end, val_end)
    test_idx = np.arange(val_end, n)
    return train_idx, val_idx, test_idx


def create_preprocessing_pipeline(categorical_cols, numerical_cols):
    """Create ColumnTransformer fit strictly on training data."""
    print("Creating preprocessing pipeline...")
    numerical_transformer = Pipeline(steps=[("scaler", StandardScaler())])
    categorical_transformer = Pipeline(steps=[("target_encoder", ce.TargetEncoder())])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numerical_transformer, numerical_cols),
            ("cat", categorical_transformer, categorical_cols),
        ]
    )
    return preprocessor


def preprocess_data(
    file_path,
    train_ratio=0.60,
    val_ratio=0.20,
    output_dir=None,
):
    """
    Execute the complete leakage-free preprocessing pipeline.

    Returns:
        tuple: (X_train, X_val, X_test, y_train, y_val, y_test, preprocessor, feature_names)
    """
    df = load_data(file_path)
    analyze_data(df)

    df_cleaned = clean_data(df)
    df_featured = engineer_features(df_cleaned)

    # Confirm no row duplication occurred during feature engineering
    assert len(df_featured) == len(df_cleaned), (
        f"Row count mismatch after feature engineering: {len(df_featured)} vs {len(df_cleaned)}"
    )

    X, y, categorical_cols, numerical_cols = prepare_features_targets(df_featured)
    train_idx, val_idx, test_idx = temporal_train_val_test_split(
        df_featured, train_ratio=train_ratio, val_ratio=val_ratio
    )

    X_train_raw, y_train = X.iloc[train_idx], y.iloc[train_idx]
    X_val_raw, y_val = X.iloc[val_idx], y.iloc[val_idx]
    X_test_raw, y_test = X.iloc[test_idx], y.iloc[test_idx]

    # Fit preprocessor ONLY on the training split (zero leakage from val/test)
    preprocessor = create_preprocessing_pipeline(categorical_cols, numerical_cols)
    X_train_processed = preprocessor.fit_transform(X_train_raw, y_train)
    X_val_processed = preprocessor.transform(X_val_raw)
    X_test_processed = preprocessor.transform(X_test_raw)

    # Exact ColumnTransformer output column order: numerical_cols + categorical_cols
    ordered_feature_names = list(numerical_cols) + list(categorical_cols)

    split_summary = {
        "split_method": "chronological_temporal",
        "train_ratio": train_ratio,
        "val_ratio": val_ratio,
        "test_ratio": round(1.0 - train_ratio - val_ratio, 4),
        "total_rows": int(len(df_featured)),
        "num_features": int(len(ordered_feature_names)),
        "numerical_features": numerical_cols,
        "categorical_features": categorical_cols,
        "splits": {
            "train": {
                "rows": int(len(y_train)),
                "fraud": int(y_train.sum()),
                "fraud_rate": float(y_train.mean()),
                "start_time": str(df_featured["trans_date_trans_time"].iloc[train_idx[0]]),
                "end_time": str(df_featured["trans_date_trans_time"].iloc[train_idx[-1]]),
            },
            "val": {
                "rows": int(len(y_val)),
                "fraud": int(y_val.sum()),
                "fraud_rate": float(y_val.mean()),
                "start_time": str(df_featured["trans_date_trans_time"].iloc[val_idx[0]]),
                "end_time": str(df_featured["trans_date_trans_time"].iloc[val_idx[-1]]),
            },
            "test": {
                "rows": int(len(y_test)),
                "fraud": int(y_test.sum()),
                "fraud_rate": float(y_test.mean()),
                "start_time": str(df_featured["trans_date_trans_time"].iloc[test_idx[0]]),
                "end_time": str(df_featured["trans_date_trans_time"].iloc[test_idx[-1]]),
            },
        },
    }

    print("Temporal split summary:")
    for split_name, info in split_summary["splits"].items():
        print(
            f"  {split_name.upper():5s}: {info['rows']:4d} rows | "
            f"{info['fraud']:3d} fraud ({info['fraud_rate']:.2%}) | "
            f"{info['start_time']} -> {info['end_time']}"
        )

    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        joblib.dump(preprocessor, os.path.join(output_dir, "preprocessor.pkl"))

        np.save(os.path.join(output_dir, "X_train.npy"), X_train_processed)
        np.save(os.path.join(output_dir, "X_val.npy"), X_val_processed)
        np.save(os.path.join(output_dir, "X_test.npy"), X_test_processed)
        np.save(os.path.join(output_dir, "y_train.npy"), y_train.to_numpy())
        np.save(os.path.join(output_dir, "y_val.npy"), y_val.to_numpy())
        np.save(os.path.join(output_dir, "y_test.npy"), y_test.to_numpy())

        with open(os.path.join(output_dir, "feature_names.txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(ordered_feature_names))

        with open(os.path.join(output_dir, "split_summary.json"), "w", encoding="utf-8") as f:
            json.dump(split_summary, f, indent=2)

        # Save raw feature snapshots for rule engine & masked prototype replay (gitignored *.csv)
        df_featured.iloc[val_idx].to_csv(os.path.join(output_dir, "val_raw_features.csv"), index=False)
        df_featured.iloc[test_idx].to_csv(os.path.join(output_dir, "test_raw_features.csv"), index=False)

    return (
        X_train_processed,
        X_val_processed,
        X_test_processed,
        y_train,
        y_val,
        y_test,
        preprocessor,
        ordered_feature_names,
    )


if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    data_file = os.path.join(base_dir, "Synthetic_Financial_datasets_log.csv")
    output_dir = os.path.join(base_dir, "data", "processed")

    print(f"Looking for dataset at: {data_file}")
    print(f"Output directory: {output_dir}")

    X_train, X_val, X_test, y_train, y_val, y_test, preprocessor, feature_names = preprocess_data(
        data_file, output_dir=output_dir
    )

    print(f"Preprocessing complete. Processed data saved to {output_dir}")
    print(f"Train shape: {X_train.shape} | Val shape: {X_val.shape} | Test shape: {X_test.shape}")
    print(f"Total features ({len(feature_names)}): {feature_names}")
