"""
Hybrid rule engine combining deterministic pre-transaction banking rules
with ML fraud probability scores.

All rules evaluate strictly pre-transaction / decision-time attributes.
"""

from typing import Dict, List, Any
import numpy as np
import pandas as pd


RULE_DEFINITIONS = {
    "R01_HIGH_VALUE_SPIKE": {
        "description": "Outflow exceeds 3x account's prior mean amount (or z-score > 2.5)",
        "weight": 25,
    },
    "R02_RAPID_DRAIN": {
        "description": "Outflow drains >=70% of pre-transaction balance within 6h of a deposit",
        "weight": 30,
    },
    "R03_VELOCITY_BURST": {
        "description": "High prior transaction velocity (>=3 in 1h or >=6 in 24h)",
        "weight": 20,
    },
    "R04_NOVEL_LARGE_OUTFLOW": {
        "description": "Outflow on new merchant AND new channel with amount > 2x prior average",
        "weight": 20,
    },
    "R05_OFF_HOURS_HIGH_VALUE": {
        "description": "Night-time (00:00-05:00) outflow exceeding 2x prior average",
        "weight": 15,
    },
    "R06_ML_HIGH_RISK": {
        "description": "ML model fraud probability >= validation-selected threshold",
        "weight": 35,
    },
}


def evaluate_transaction_rules(
    row: Dict[str, Any],
    ml_probability: float,
    ml_threshold: float,
) -> Dict[str, Any]:
    """
    Evaluate a single transaction against deterministic pre-transaction rules
    plus the ML model probability.
    """
    triggered: List[str] = []
    score = 0.0

    is_outflow = int(row.get("is_outflow", 1)) == 1
    prior_tx_count = int(row.get("prior_tx_count", 0))
    amt_to_avg = float(row.get("amt_to_avg_ratio", 1.0))
    amt_zscore = float(row.get("amt_zscore", 0.0))
    balance_drain = float(row.get("balance_drain_ratio", 0.0))
    wd_after_dep_h = float(row.get("withdrawal_after_deposit_hours", 999.0))
    tx_1h = int(row.get("tx_count_1h", 0))
    tx_24h = int(row.get("tx_count_24h", 0))
    is_new_merch = int(row.get("is_new_merchant_for_acct", 0)) == 1
    is_new_ch = int(row.get("is_new_channel_for_acct", 0)) == 1
    is_night = int(row.get("is_night_tx", 0)) == 1

    # R01: High-value spike relative to prior history
    if is_outflow and prior_tx_count >= 2 and (amt_to_avg >= 3.0 or amt_zscore >= 2.5):
        triggered.append("R01_HIGH_VALUE_SPIKE")
        score += RULE_DEFINITIONS["R01_HIGH_VALUE_SPIKE"]["weight"]

    # R02: Rapid deposit-and-drain behavior
    if is_outflow and balance_drain >= 0.70 and wd_after_dep_h <= 6.0:
        triggered.append("R02_RAPID_DRAIN")
        score += RULE_DEFINITIONS["R02_RAPID_DRAIN"]["weight"]

    # R03: Prior transaction velocity burst
    if tx_1h >= 3 or tx_24h >= 6:
        triggered.append("R03_VELOCITY_BURST")
        score += RULE_DEFINITIONS["R03_VELOCITY_BURST"]["weight"]

    # R04: Novel merchant + novel channel with elevated outflow
    if is_outflow and prior_tx_count >= 2 and is_new_merch and is_new_ch and amt_to_avg >= 2.0:
        triggered.append("R04_NOVEL_LARGE_OUTFLOW")
        score += RULE_DEFINITIONS["R04_NOVEL_LARGE_OUTFLOW"]["weight"]

    # R05: Off-hours elevated outflow
    if is_outflow and prior_tx_count >= 2 and is_night and amt_to_avg >= 2.0:
        triggered.append("R05_OFF_HOURS_HIGH_VALUE")
        score += RULE_DEFINITIONS["R05_OFF_HOURS_HIGH_VALUE"]["weight"]

    # R06: ML probability exceeds validation-selected threshold
    if ml_probability >= ml_threshold:
        triggered.append("R06_ML_HIGH_RISK")
        score += RULE_DEFINITIONS["R06_ML_HIGH_RISK"]["weight"]

    # Add scaled ML probability contribution (up to 30 pts)
    score = min(100.0, score + min(30.0, float(ml_probability) * 30.0))

    if score >= 75:
        risk_level = "CRITICAL"
        action = "HOLD_TRANSACTION"
    elif score >= 50:
        risk_level = "HIGH"
        action = "MANUAL_REVIEW"
    elif score >= 25:
        risk_level = "MEDIUM"
        action = "STEP_UP_2FA"
    else:
        risk_level = "LOW"
        action = "ALLOW"

    return {
        "risk_score": round(score, 2),
        "risk_level": risk_level,
        "recommended_action": action,
        "triggered_rules": triggered,
        "rule_count": len(triggered),
        "ml_probability": float(ml_probability),
        "ml_threshold": float(ml_threshold),
    }


def evaluate_batch_rules(
    raw_df: pd.DataFrame,
    ml_probabilities: np.ndarray,
    ml_threshold: float,
) -> pd.DataFrame:
    """Evaluate a batch of transactions and return a summary DataFrame."""
    results = []
    for i in range(len(raw_df)):
        row_dict = raw_df.iloc[i].to_dict()
        res = evaluate_transaction_rules(row_dict, float(ml_probabilities[i]), float(ml_threshold))
        res["triggered_rules_str"] = ", ".join(res["triggered_rules"]) if res["triggered_rules"] else "NONE"
        results.append(res)
    return pd.DataFrame(results)
