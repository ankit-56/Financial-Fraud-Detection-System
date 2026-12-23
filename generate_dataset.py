"""
Synthetic financial transaction dataset generator for the
Secure Financial Transaction Fraud Detection and Monitoring System.

Generates chronologically ordered account transactions including
deposits, withdrawals, transfers, payments, channels, and running
pre-/post-transaction balances.
"""

from datetime import datetime, timedelta
import numpy as np
import pandas as pd


def generate_synthetic_data(n_samples=6000, fraud_ratio=0.035, random_state=42, output_path="Synthetic_Financial_datasets_log.csv"):
    rng = np.random.default_rng(random_state)

    start_date = datetime(2023, 1, 1, 0, 0, 0)
    # Exponential inter-arrival times (~18 minutes mean) for chronological order
    minutes_delta = np.maximum(1, rng.exponential(scale=18, size=n_samples).astype(int))
    time_offsets = np.cumsum(minutes_delta)
    dates = [start_date + timedelta(minutes=int(m)) for m in time_offsets]

    n_customers = 200
    customers = [f"CC_{i:04d}" for i in range(1, n_customers + 1)]
    merchants = [
        "merchant_retail", "merchant_online_store", "merchant_gas_station",
        "merchant_luxury_goods", "merchant_electronics", "merchant_travel",
        "merchant_gaming", "merchant_grocery", "merchant_atm_hub", "merchant_payroll"
    ]
    categories = [
        "shopping_net", "grocery_pos", "gas_transport", "entertainment",
        "travel", "misc_net", "personal_care", "cash_ops", "salary_credit"
    ]
    tx_types = ["deposit", "withdrawal", "transfer", "payment"]
    tx_type_probs = [0.22, 0.24, 0.22, 0.32]
    channels = ["UPI", "IMPS", "NEFT", "ATM", "CARD", "WEB"]
    normal_channel_probs = [0.30, 0.14, 0.12, 0.14, 0.18, 0.12]
    fraud_channel_probs = [0.22, 0.25, 0.08, 0.10, 0.15, 0.20]

    # Per-account state for realistic running balances and preferred channels
    acct_balances = {c: round(float(rng.uniform(400.0, 4500.0)), 2) for c in customers}
    acct_home_channel = {c: str(rng.choice(channels, p=normal_channel_probs)) for c in customers}

    # Pre-select candidate fraud indices evenly across the timeline so train/val/test
    # temporal splits all contain representative fraud events.
    n_fraud = int(round(n_samples * fraud_ratio))
    strata = np.array_split(np.arange(50, n_samples), n_fraud)
    fraud_indices = set(int(rng.choice(s)) for s in strata if len(s) > 0)

    records = []
    # Track recent deposit timestamps to inject realistic deposit-and-rapid-drain patterns
    last_deposit_time = {}
    acct_tx_history = {c: [] for c in customers}

    for i in range(n_samples):
        ts = dates[i]
        cc_num = str(rng.choice(customers))
        is_fraud = 1 if i in fraud_indices else 0
        bal_before = round(acct_balances[cc_num], 2)

        if is_fraud:
            # Fraudulent transactions lean toward outflows (withdrawal/transfer/payment)
            tx_type = str(rng.choice(["withdrawal", "transfer", "payment"], p=[0.40, 0.40, 0.20]))
            channel = str(rng.choice(channels, p=fraud_channel_probs))
            merchant = str(rng.choice(["merchant_luxury_goods", "merchant_online_store", "merchant_electronics", "merchant_gaming", "merchant_atm_hub"], p=[0.28, 0.25, 0.20, 0.15, 0.12]))
            category = str(rng.choice(["shopping_net", "misc_net", "cash_ops", "travel"], p=[0.35, 0.30, 0.20, 0.15]))

            prior_amts = acct_tx_history[cc_num]
            base_amt = float(np.mean(prior_amts[-10:])) if prior_amts else float(np.exp(3.8))
            pattern = str(rng.choice(["spike", "drain", "moderate_burst"], p=[0.40, 0.35, 0.25]))

            if pattern == "drain" and bal_before > 80.0:
                amt = round(bal_before * float(rng.uniform(0.68, 0.96)), 2)
                # Move timestamp closer if account had a recent deposit
                if cc_num in last_deposit_time and (ts - last_deposit_time[cc_num]).total_seconds() > 6 * 3600:
                    pass
            elif pattern == "spike":
                amt = round(base_amt * float(rng.uniform(2.8, 6.5)), 2)
            else:
                amt = round(base_amt * float(rng.uniform(1.6, 3.2)), 2)

            amt = max(15.0, amt)
            # Keep outflows realistic while occasionally exceeding balance (overdraft attempt)
            bal_after = round(max(0.0, bal_before - amt), 2)
        else:
            tx_type = str(rng.choice(tx_types, p=tx_type_probs))
            # Prefer account's home channel 65% of the time for realistic behavior
            if rng.random() < 0.65:
                channel = acct_home_channel[cc_num]
            else:
                channel = str(rng.choice(channels, p=normal_channel_probs))

            if tx_type == "deposit":
                merchant = "merchant_payroll" if rng.random() < 0.55 else "merchant_atm_hub"
                category = "salary_credit" if merchant == "merchant_payroll" else "cash_ops"
                amt = round(float(rng.lognormal(mean=4.8, sigma=0.75)), 2)
                bal_after = round(bal_before + amt, 2)
                last_deposit_time[cc_num] = ts
            else:
                merchant = str(rng.choice(merchants[:-1]))
                category = str(rng.choice(categories[:-1]))
                amt = round(float(rng.lognormal(mean=3.5, sigma=0.95)), 2)
                # Occasional legitimate large purchase keeps classes realistically overlapping
                if rng.random() < 0.03:
                    amt = round(amt * float(rng.uniform(2.5, 4.5)), 2)
                amt = max(1.0, amt)
                # Prevent balance collapse from repeated normal outflows
                if amt > bal_before * 0.85 and rng.random() < 0.75:
                    amt = round(max(5.0, bal_before * float(rng.uniform(0.05, 0.45))), 2)
                bal_after = round(max(0.0, bal_before - amt), 2)

        acct_balances[cc_num] = bal_after
        acct_tx_history[cc_num].append(amt)

        records.append({
            "tx_id": f"TX_{i + 1:06d}",
            "trans_date_trans_time": ts.strftime("%Y-%m-%d %H:%M:%S"),
            "cc_num": cc_num,
            "transaction_type": tx_type,
            "channel": channel,
            "merchant": merchant,
            "category": category,
            "amt": amt,
            "balance_before": bal_before,
            "balance_after": bal_after,
            "isFraud": is_fraud,
        })

    df = pd.DataFrame(records)
    df.to_csv(output_path, index=False)
    print(
        f"Generated synthetic dataset with {len(df)} transactions "
        f"({df['isFraud'].sum()} fraudulent, {df['isFraud'].mean():.2%}) "
        f"saved to {output_path}"
    )
    print("Transaction type distribution:")
    print(df["transaction_type"].value_counts().to_dict())
    return df


if __name__ == "__main__":
    generate_synthetic_data()
