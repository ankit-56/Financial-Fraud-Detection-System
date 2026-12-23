import numpy as np
import pandas as pd
from datetime import datetime, timedelta

def generate_synthetic_data(n_samples=5000, fraud_ratio=0.03, random_state=42):
    np.random.seed(random_state)
    
    start_date = datetime(2023, 1, 1, 0, 0, 0)
    time_offsets = [timedelta(minutes=int(x)) for x in np.random.exponential(scale=15, size=n_samples).cumsum()]
    dates = [start_date + offset for offset in time_offsets]
    
    customers = [f"CC_{i:04d}" for i in range(1, 201)]
    merchants = [f"fraud_{m}" for m in ["retail", "online_store", "gas_station", "luxury_goods", "electronics", "travel", "gaming", "grocery"]]
    categories = ["shopping_net", "grocery_pos", "gas_transport", "entertainment", "travel", "misc_net", "personal_care"]
    #intution Generated
    cc_nums = np.random.choice(customers, size=n_samples)
    merchant_choices = np.random.choice(merchants, size=n_samples)
    category_choices = np.random.choice(categories, size=n_samples)
    
    # Amounts: normal lognormal distribution
    amounts = np.round(np.random.lognormal(mean=3.5, sigma=1.2, size=n_samples), 2)
    
    # Fraud indicators --> For the generation  of fthe analysis of the report
    n_fraud = int(n_samples * fraud_ratio)
    fraud_indices = np.random.choice(n_samples, size=n_fraud, replace=False)
    
    is_fraud = np.zeros(n_samples, dtype=int)
    is_fraud[fraud_indices] = 1
    
    # High-value amounts for fraud transactions
    amounts[fraud_indices] = np.round(amounts[fraud_indices] * np.random.uniform(3.0, 8.0, size=n_fraud), 2)
    
    df = pd.DataFrame({
        'trans_date_trans_time': [d.strftime('%Y-%m-%d %H:%M:%S') for d in dates],
        'cc_num': cc_nums,
        'merchant': merchant_choices,
        'category': category_choices,
        'amt': amounts,
        'isFraud': is_fraud
    })
    
    df.to_csv("Synthetic_Financial_datasets_log.csv", index=False)
    print(f"Generated synthetic dataset with {len(df)} transactions ({df['isFraud'].sum()} fraudulent) saved to Synthetic_Financial_datasets_log.csv")

if __name__ == "__main__":
    generate_synthetic_data()
