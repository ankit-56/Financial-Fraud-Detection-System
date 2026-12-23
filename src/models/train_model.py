"""
Leakage-free model training module for the
Secure Financial Transaction Fraud Detection and Monitoring System.

Key guarantees:
1. SMOTE-Tomek resampling is applied ONLY to the training split.
2. Hyperparameter tuning (Optuna) uses ONLY the validation split (`X_val`, `y_val`).
3. Decision thresholds and ensemble weights are chosen ONLY on the validation split.
4. Held-out test split (`X_test`, `y_test`) is evaluated ONCE at the end with frozen
   validation-selected thresholds and weights.
"""

import json
import os
import sys
import time
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
import seaborn as sns
import lightgbm as lgb
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

# Reduce noisy Optuna trial logs
optuna.logging.set_verbosity(optuna.logging.WARNING)


def train_random_forest(X_train, y_train, params=None, random_state=42):
    print("Training Random Forest classifier...")
    class_counts = np.bincount(y_train)
    total_samples = len(y_train)
    class_weight_dict = {
        0: float(total_samples / (2 * class_counts[0])),
        1: float(total_samples / (2 * class_counts[1])),
    }

    if params is None:
        params = {
            "n_estimators": 200,
            "max_depth": 14,
            "min_samples_split": 4,
            "min_samples_leaf": 2,
            "class_weight": class_weight_dict,
            "random_state": random_state,
            "n_jobs": -1,
            "bootstrap": True,
        }
    else:
        params = dict(params)
        params.setdefault("class_weight", class_weight_dict)
        params.setdefault("random_state", random_state)
        params.setdefault("n_jobs", -1)

    model = RandomForestClassifier(**params)
    model.fit(X_train, y_train)
    return model


def train_xgboost(X_train, y_train, params=None, random_state=42):
    print("Training XGBoost classifier...")
    scale_pos_weight = float(np.sum(y_train == 0) / max(1, np.sum(y_train == 1)))

    if params is None:
        params = {
            "n_estimators": 200,
            "max_depth": 6,
            "learning_rate": 0.05,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "objective": "binary:logistic",
            "scale_pos_weight": scale_pos_weight,
            "random_state": random_state,
            "n_jobs": -1,
            "eval_metric": "aucpr",
        }
    else:
        params = dict(params)
        params.setdefault("scale_pos_weight", scale_pos_weight)
        params.setdefault("objective", "binary:logistic")
        params.setdefault("random_state", random_state)
        params.setdefault("n_jobs", -1)
        params.setdefault("eval_metric", "aucpr")

    model = xgb.XGBClassifier(**params)
    model.fit(X_train, y_train)
    return model


def train_lightgbm(X_train, y_train, params=None, random_state=42):
    print("Training LightGBM classifier...")
    class_counts = np.bincount(y_train)
    total_samples = len(y_train)
    class_weight_dict = {
        0: float(total_samples / (2 * class_counts[0])),
        1: float(total_samples / (2 * class_counts[1])),
    }

    if params is None:
        params = {
            "n_estimators": 200,
            "max_depth": 6,
            "learning_rate": 0.05,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "objective": "binary",
            "class_weight": class_weight_dict,
            "random_state": random_state,
            "n_jobs": -1,
            "num_leaves": 31,
            "min_child_samples": 20,
            "verbose": -1,
        }
    else:
        params = dict(params)
        params.setdefault("class_weight", class_weight_dict)
        params.setdefault("objective", "binary")
        params.setdefault("random_state", random_state)
        params.setdefault("n_jobs", -1)
        params.setdefault("verbose", -1)

    model = lgb.LGBMClassifier(**params)
    model.fit(X_train, y_train)
    return model


def train_logistic_regression(X_train, y_train, params=None, random_state=42):
    print("Training Logistic Regression classifier...")
    if params is None:
        params = {
            "C": 1.0,
            "solver": "liblinear",
            "class_weight": "balanced",
            "random_state": random_state,
            "max_iter": 1000,
        }
    model = LogisticRegression(**params)
    model.fit(X_train, y_train)
    return model


def predict_proba_positive(model, X):
    """Return positive-class probabilities for single models or ensemble dicts."""
    if isinstance(model, dict) and "models" in model:
        models = model["models"]
        weights = model["weights"]
        probs = np.zeros(X.shape[0], dtype=float)
        for m, w in zip(models, weights):
            probs += float(w) * m.predict_proba(X)[:, 1]
        return probs
    return model.predict_proba(X)[:, 1]


def find_optimal_threshold(y_val, y_val_proba, metric="f1"):
    """
    Select optimal decision threshold STRICTLY on the validation set.
    Searches a broad probability grid [0.05, 0.95] plus fine lower range [0.01, 0.20].
    """
    thresholds = np.unique(np.concatenate([
        np.linspace(0.01, 0.20, 40),
        np.linspace(0.20, 0.95, 76),
    ]))
    best_threshold = 0.5
    best_score = -1.0

    for thr in thresholds:
        y_pred = (y_val_proba >= thr).astype(int)
        if y_pred.sum() == 0:
            continue
        if metric == "f1":
            score = f1_score(y_val, y_pred, zero_division=0)
        elif metric == "precision":
            score = precision_score(y_val, y_pred, zero_division=0)
        elif metric == "recall":
            score = recall_score(y_val, y_pred, zero_division=0)
        else:
            raise ValueError(f"Unsupported metric: {metric}")

        if score > best_score:
            best_score = float(score)
            best_threshold = float(thr)

    print(f"  Validation optimal threshold ({metric}): {best_threshold:.4f} (val score: {best_score:.4f})")
    return best_threshold


def compute_metrics(y_true, y_pred_proba, threshold, model_name="Model"):
    """Compute metrics at a fixed, pre-selected threshold."""
    y_pred = (y_pred_proba >= threshold).astype(int)
    return {
        "model_name": model_name,
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
        "auc_roc": float(roc_auc_score(y_true, y_pred_proba)),
        "avg_precision": float(average_precision_score(y_true, y_pred_proba)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }


def evaluate_model(model, X_val, y_val, X_test, y_test, model_name="Model", fixed_threshold=None):
    """
    Tune decision threshold on VALIDATION set (`X_val`, `y_val`), then evaluate
    ONCE on the held-out TEST set (`X_test`, `y_test`).
    """
    print(f"\nEvaluating {model_name} (threshold selected on VALIDATION only)...")
    val_proba = predict_proba_positive(model, X_val)
    test_proba = predict_proba_positive(model, X_test)

    if fixed_threshold is None:
        threshold = find_optimal_threshold(y_val, val_proba, metric="f1")
    else:
        threshold = float(fixed_threshold)

    val_metrics = compute_metrics(y_val, val_proba, threshold, model_name=model_name)
    test_metrics = compute_metrics(y_test, test_proba, threshold, model_name=model_name)
    test_pred = (test_proba >= threshold).astype(int)

    print(
        f"  VAL  | Thr={threshold:.4f} | Acc={val_metrics['accuracy']:.4f} "
        f"Prec={val_metrics['precision']:.4f} Rec={val_metrics['recall']:.4f} "
        f"F1={val_metrics['f1_score']:.4f} AUC={val_metrics['auc_roc']:.4f} "
        f"PR-AUC={val_metrics['avg_precision']:.4f}"
    )
    print(
        f"  TEST | Thr={threshold:.4f} | Acc={test_metrics['accuracy']:.4f} "
        f"Prec={test_metrics['precision']:.4f} Rec={test_metrics['recall']:.4f} "
        f"F1={test_metrics['f1_score']:.4f} AUC={test_metrics['auc_roc']:.4f} "
        f"PR-AUC={test_metrics['avg_precision']:.4f}"
    )
    print(classification_report(y_test, test_pred, zero_division=0))

    return {
        "model_name": model_name,
        "threshold": threshold,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "y_test": y_test,
        "y_pred": test_pred,
        "y_pred_proba": test_proba,
        "confusion_matrix": np.array(test_metrics["confusion_matrix"]),
        **test_metrics,
    }


def optimize_hyperparameters(X_train, y_train, X_val, y_val, model_type="xgboost", n_trials=25, random_state=42):
    """Optimize hyperparameters using Optuna maximizing validation PR-AUC (threshold-free)."""
    print(f"Optimizing hyperparameters for {model_type} on VALIDATION PR-AUC ({n_trials} trials)...")

    def objective(trial):
        if model_type == "random_forest":
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 80, 260),
                "max_depth": trial.suggest_int("max_depth", 4, 18),
                "min_samples_split": trial.suggest_int("min_samples_split", 2, 12),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
                "class_weight": "balanced",
                "random_state": random_state,
                "n_jobs": -1,
            }
            model = RandomForestClassifier(**params)
        elif model_type == "xgboost":
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 80, 260),
                "max_depth": trial.suggest_int("max_depth", 3, 10),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
                "gamma": trial.suggest_float("gamma", 0.0, 3.0),
                "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
                "reg_alpha": trial.suggest_float("reg_alpha", 0.0, 2.0),
                "reg_lambda": trial.suggest_float("reg_lambda", 0.5, 5.0),
                "scale_pos_weight": float(np.sum(y_train == 0) / max(1, np.sum(y_train == 1))),
                "objective": "binary:logistic",
                "eval_metric": "aucpr",
                "random_state": random_state,
                "n_jobs": -1,
            }
            model = xgb.XGBClassifier(**params)
        elif model_type == "lightgbm":
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 80, 260),
                "max_depth": trial.suggest_int("max_depth", 3, 12),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
                "min_child_samples": trial.suggest_int("min_child_samples", 10, 80),
                "reg_alpha": trial.suggest_float("reg_alpha", 0.0, 2.0),
                "reg_lambda": trial.suggest_float("reg_lambda", 0.0, 5.0),
                "class_weight": "balanced",
                "objective": "binary",
                "random_state": random_state,
                "n_jobs": -1,
                "verbose": -1,
            }
            model = lgb.LGBMClassifier(**params)
        else:
            raise ValueError(f"Unsupported model type: {model_type}")

        model.fit(X_train, y_train)
        val_proba = model.predict_proba(X_val)[:, 1]
        return float(average_precision_score(y_val, val_proba))

    sampler = optuna.samplers.TPESampler(seed=random_state)
    study = optuna.create_study(direction="maximize", study_name=f"{model_type}_val_pr_auc", sampler=sampler)
    study.optimize(objective, n_trials=n_trials)
    print(f"  Best validation PR-AUC for {model_type}: {study.best_value:.4f}")
    return study.best_params


def optimize_ensemble_weights_on_val(models_list, X_val, y_val, step=0.1):
    """
    Search convex weight simplex (w_0 + w_1 + w_2 = 1) strictly on VALIDATION set
    to maximize validation PR-AUC.
    """
    probas = [m.predict_proba(X_val)[:, 1] for m in models_list]
    best_weights = [1.0 / len(models_list)] * len(models_list)
    best_pr_auc = -1.0

    steps = int(round(1.0 / step))
    for i in range(steps + 1):
        for j in range(steps + 1 - i):
            k = steps - i - j
            w = [i * step, j * step, k * step]
            blended = w[0] * probas[0] + w[1] * probas[1] + w[2] * probas[2]
            score = float(average_precision_score(y_val, blended))
            if score > best_pr_auc:
                best_pr_auc = score
                best_weights = w

    print(f"Validation-selected ensemble weights (RF, XGB, LGB): {[round(x, 2) for x in best_weights]} (val PR-AUC={best_pr_auc:.4f})")
    return best_weights


def create_ensemble(models, weights=None):
    if weights is None:
        weights = [1.0 / len(models)] * len(models)
    weights = np.array(weights, dtype=float)
    weights = weights / np.sum(weights)
    return {"models": models, "weights": weights.tolist()}


def visualize_model_performance(evaluation_results, output_dir=None):
    model_name = evaluation_results["model_name"]
    y_test = evaluation_results.get("y_test")
    y_pred_proba = evaluation_results["y_pred_proba"]
    cm = evaluation_results["confusion_matrix"]

    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False)
    plt.title(f"Confusion Matrix (Test) - {model_name}")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    if output_dir:
        plt.savefig(os.path.join(output_dir, f"{model_name}_confusion_matrix.png"), bbox_inches="tight")
    plt.close()

    if y_test is not None:
        plt.figure(figsize=(8, 6))
        fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
        plt.plot(fpr, tpr, label=f'AUC = {evaluation_results["auc_roc"]:.4f}')
        plt.plot([0, 1], [0, 1], "k--")
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title(f"ROC Curve (Test) - {model_name}")
        plt.legend(loc="lower right")
        if output_dir:
            plt.savefig(os.path.join(output_dir, f"{model_name}_roc_curve.png"), bbox_inches="tight")
        plt.close()

        plt.figure(figsize=(8, 6))
        precision, recall, _ = precision_recall_curve(y_test, y_pred_proba)
        plt.plot(recall, precision, label=f'PR-AUC = {evaluation_results["avg_precision"]:.4f}')
        plt.xlabel("Recall")
        plt.ylabel("Precision")
        plt.title(f"Precision-Recall Curve (Test) - {model_name}")
        plt.legend(loc="lower left")
        if output_dir:
            plt.savefig(os.path.join(output_dir, f"{model_name}_pr_curve.png"), bbox_inches="tight")
        plt.close()


def compare_models(results, output_dir=None):
    rows = []
    for key, res in results.items():
        rows.append({
            "Model": key,
            "Threshold (Val)": res["threshold"],
            "Val F1": res["val_metrics"]["f1_score"],
            "Val PR-AUC": res["val_metrics"]["avg_precision"],
            "Test Accuracy": res["test_metrics"]["accuracy"],
            "Test Precision": res["test_metrics"]["precision"],
            "Test Recall": res["test_metrics"]["recall"],
            "Test F1": res["test_metrics"]["f1_score"],
            "Test AUC-ROC": res["test_metrics"]["auc_roc"],
            "Test PR-AUC": res["test_metrics"]["avg_precision"],
        })
    df_cmp = pd.DataFrame(rows)
    print("\nModel Comparison (thresholds & weights selected on VALIDATION; final scores on TEST):")
    print(df_cmp.to_string(index=False))

    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        plot_metrics = ["Test Accuracy", "Test Precision", "Test Recall", "Test F1", "Test AUC-ROC", "Test PR-AUC"]
        plt.figure(figsize=(15, 10))
        for i, metric in enumerate(plot_metrics):
            plt.subplot(2, 3, i + 1)
            sns.barplot(x="Model", y=metric, data=df_cmp)
            plt.title(metric)
            plt.xticks(rotation=35, ha="right")
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "model_comparison.png"), bbox_inches="tight")
        plt.close()

        # Radar chart
        radar_cols = ["Test Accuracy", "Test Precision", "Test Recall", "Test F1", "Test AUC-ROC"]
        N = len(radar_cols)
        angles = [n / float(N) * 2 * np.pi for n in range(N)] + [0]
        plt.figure(figsize=(9, 7))
        ax = plt.subplot(111, polar=True)
        plt.xticks(angles[:-1], ["Accuracy", "Precision", "Recall", "F1", "AUC-ROC"])
        for i, row in df_cmp.iterrows():
            vals = [row[c] for c in radar_cols] + [row[radar_cols[0]]]
            ax.plot(angles, vals, linewidth=2, label=row["Model"])
            ax.fill(angles, vals, alpha=0.08)
        plt.legend(loc="upper right", bbox_to_anchor=(1.25, 1.1))
        plt.title("Held-Out Test Set Comparison (Validation-Tuned Thresholds)")
        plt.savefig(os.path.join(output_dir, "model_comparison_radar.png"), bbox_inches="tight")
        plt.close()

    return df_cmp


def save_model(model, model_path, model_name, metadata=None):
    os.makedirs(model_path, exist_ok=True)
    model_dict = {
        "model": model,
        "metadata": metadata or {},
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    full_path = os.path.join(model_path, f"{model_name}.pkl")
    joblib.dump(model_dict, full_path)
    print(f"  Saved {full_path}")


def load_model(model_path, model_name):
    return joblib.load(os.path.join(model_path, f"{model_name}.pkl"))


def train_and_evaluate_all_models(
    X_train,
    y_train,
    X_val,
    y_val,
    X_test,
    y_test,
    optimize=True,
    n_trials=25,
    output_dir=None,
):
    """Train all models on training split, tune on validation split, evaluate once on test."""
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    vis_dir = os.path.join(output_dir, "visualizations") if output_dir else None
    mdl_dir = os.path.join(output_dir, "models") if output_dir else None

    models = {}
    results = {}

    # 1. Logistic Regression baseline
    lr_model = train_logistic_regression(X_train, y_train)
    models["logistic_regression"] = lr_model
    results["logistic_regression"] = evaluate_model(
        lr_model, X_val, y_val, X_test, y_test, "Logistic Regression"
    )
    if output_dir:
        visualize_model_performance(results["logistic_regression"], vis_dir)
        save_model(
            lr_model, mdl_dir, "logistic_regression",
            {
                "type": "baseline",
                "threshold": results["logistic_regression"]["threshold"],
                "threshold_source": "validation_split",
                "val_metrics": results["logistic_regression"]["val_metrics"],
                "test_metrics": results["logistic_regression"]["test_metrics"],
            },
        )

    # 2. Random Forest
    rf_params = (
        optimize_hyperparameters(X_train, y_train, X_val, y_val, "random_forest", n_trials=n_trials)
        if optimize else None
    )
    rf_model = train_random_forest(X_train, y_train, rf_params)
    models["random_forest"] = rf_model
    results["random_forest"] = evaluate_model(
        rf_model, X_val, y_val, X_test, y_test, "Random Forest"
    )
    if output_dir:
        visualize_model_performance(results["random_forest"], vis_dir)
        save_model(
            rf_model, mdl_dir, "random_forest",
            {
                "params": rf_params,
                "threshold": results["random_forest"]["threshold"],
                "threshold_source": "validation_split",
                "val_metrics": results["random_forest"]["val_metrics"],
                "test_metrics": results["random_forest"]["test_metrics"],
            },
        )

    # 3. XGBoost
    xgb_params = (
        optimize_hyperparameters(X_train, y_train, X_val, y_val, "xgboost", n_trials=n_trials)
        if optimize else None
    )
    xgb_model = train_xgboost(X_train, y_train, xgb_params)
    models["xgboost"] = xgb_model
    results["xgboost"] = evaluate_model(
        xgb_model, X_val, y_val, X_test, y_test, "XGBoost"
    )
    if output_dir:
        visualize_model_performance(results["xgboost"], vis_dir)
        save_model(
            xgb_model, mdl_dir, "xgboost",
            {
                "params": xgb_params,
                "threshold": results["xgboost"]["threshold"],
                "threshold_source": "validation_split",
                "val_metrics": results["xgboost"]["val_metrics"],
                "test_metrics": results["xgboost"]["test_metrics"],
            },
        )

    # 4. LightGBM
    lgb_params = (
        optimize_hyperparameters(X_train, y_train, X_val, y_val, "lightgbm", n_trials=n_trials)
        if optimize else None
    )
    lgb_model = train_lightgbm(X_train, y_train, lgb_params)
    models["lightgbm"] = lgb_model
    results["lightgbm"] = evaluate_model(
        lgb_model, X_val, y_val, X_test, y_test, "LightGBM"
    )
    if output_dir:
        visualize_model_performance(results["lightgbm"], vis_dir)
        save_model(
            lgb_model, mdl_dir, "lightgbm",
            {
                "params": lgb_params,
                "threshold": results["lightgbm"]["threshold"],
                "threshold_source": "validation_split",
                "val_metrics": results["lightgbm"]["val_metrics"],
                "test_metrics": results["lightgbm"]["test_metrics"],
            },
        )

    # 5. Weighted Ensemble — weights AND threshold selected STRICTLY on validation split
    ens_models = [models["random_forest"], models["xgboost"], models["lightgbm"]]
    weights = optimize_ensemble_weights_on_val(ens_models, X_val, y_val, step=0.1)
    ensemble = create_ensemble(ens_models, weights)
    models["ensemble"] = ensemble
    results["ensemble"] = evaluate_model(
        ensemble, X_val, y_val, X_test, y_test, "Ensemble"
    )
    if output_dir:
        visualize_model_performance(results["ensemble"], vis_dir)
        save_model(
            ensemble, mdl_dir, "ensemble",
            {
                "weights": ensemble["weights"],
                "member_models": ["random_forest", "xgboost", "lightgbm"],
                "weights_source": "validation_split_pr_auc_grid",
                "threshold": results["ensemble"]["threshold"],
                "threshold_source": "validation_split",
                "val_metrics": results["ensemble"]["val_metrics"],
                "test_metrics": results["ensemble"]["test_metrics"],
            },
        )

    # Compare models & persist structured metrics summary for dashboard
    if output_dir:
        compare_models(results, vis_dir)
        summary_payload = {
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "methodology": {
                "split": "chronological_temporal (60% train / 20% val / 20% test)",
                "resampling": "SMOTE-Tomek applied ONLY to training split",
                "hyperparameter_tuning": "Optuna maximizing VALIDATION PR-AUC",
                "threshold_selection": "Maximizing VALIDATION F1 (never test)",
                "ensemble_weights": "Simplex grid maximizing VALIDATION PR-AUC (never test)",
            },
            "models": {
                k: {
                    "threshold": v["threshold"],
                    "val_metrics": v["val_metrics"],
                    "test_metrics": v["test_metrics"],
                    **({"weights": ensemble["weights"]} if k == "ensemble" else {}),
                }
                for k, v in results.items()
            },
        }
        with open(os.path.join(output_dir, "metrics_summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary_payload, f, indent=2)

    return models, results


if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    src_dir = os.path.join(base_dir, "src")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)

    from features.resampling import apply_smote_tomek

    processed_dir = os.path.join(base_dir, "data", "processed")
    output_dir = os.path.join(base_dir, "models")

    print(f"Loading temporal splits from {processed_dir}...")
    X_train = np.load(os.path.join(processed_dir, "X_train.npy"))
    X_val = np.load(os.path.join(processed_dir, "X_val.npy"))
    X_test = np.load(os.path.join(processed_dir, "X_test.npy"))
    y_train = np.load(os.path.join(processed_dir, "y_train.npy"))
    y_val = np.load(os.path.join(processed_dir, "y_val.npy"))
    y_test = np.load(os.path.join(processed_dir, "y_test.npy"))

    print(f"Train: {X_train.shape} (class={np.bincount(y_train)})")
    print(f"Val:   {X_val.shape} (class={np.bincount(y_val)})")
    print(f"Test:  {X_test.shape} (class={np.bincount(y_test)})")

    # Resample ONLY the training split — val and test remain untouched
    X_train_resampled, y_train_resampled = apply_smote_tomek(
        X_train, y_train, random_state=42, sampling_strategy=0.15
    )

    train_and_evaluate_all_models(
        X_train_resampled,
        y_train_resampled,
        X_val,
        y_val,
        X_test,
        y_test,
        optimize=True,
        n_trials=25,
        output_dir=output_dir,
    )
    print("Leakage-free model training and evaluation complete.")
