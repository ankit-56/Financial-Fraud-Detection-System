"""
Strictly causal (pre-transaction only) feature engineering for deposit/withdrawal
and account behavior analysis.

Every historical feature for transaction `t` is computed exclusively from
transactions strictly earlier than `t` (no future rows, no label leakage,
no post-transaction `balance_after` leakage).
"""

from collections import defaultdict, deque
import numpy as np
import pandas as pd


# Columns that must NEVER be fed into ML features (identifiers, raw time, target, post-tx state)
EXCLUDED_FEATURE_COLUMNS = [
    "tx_id",
    "isFraud",
    "trans_date_trans_time",
    "cc_num",
    "balance_after",
]


def _running_mean_std(count: int, total: float, sum_sq: float):
    if count == 0:
        return 0.0, 0.0
    mean = total / count
    if count < 2:
        return mean, 0.0
    # Sample variance (ddof=1), clamped against floating-point negatives
    var = (sum_sq - (total * total) / count) / (count - 1)
    return mean, float(np.sqrt(max(0.0, var)))


def engineer_behavior_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute deposit/withdrawal and account behavior features using strictly
    pre-transaction information.

    The input DataFrame is sorted chronologically by `trans_date_trans_time`
    (with stable tie-breaking) and returned in that exact chronological order
    with NO duplicate-merge row multiplication.
    """
    df_work = df.copy()
    if "trans_date_trans_time" in df_work.columns:
        df_work["trans_date_trans_time"] = pd.to_datetime(df_work["trans_date_trans_time"])

    # Guarantee deterministic chronological order before computing causal features
    sort_cols = []
    if "trans_date_trans_time" in df_work.columns:
        sort_cols.append("trans_date_trans_time")
    if "tx_id" in df_work.columns:
        sort_cols.append("tx_id")
    if sort_cols:
        df_work = df_work.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)
    else:
        df_work = df_work.reset_index(drop=True)

    # Provide sensible defaults if legacy CSV lacks new columns
    if "transaction_type" not in df_work.columns:
        df_work["transaction_type"] = "payment"
    if "channel" not in df_work.columns:
        df_work["channel"] = "CARD"
    if "balance_before" not in df_work.columns:
        df_work["balance_before"] = 0.0

    n = len(df_work)

    # Per-account strictly-past state trackers
    acct_count = defaultdict(int)
    acct_sum = defaultdict(float)
    acct_sum_sq = defaultdict(float)
    acct_max = defaultdict(float)
    acct_first_ts = {}
    acct_last_ts = {}
    acct_last_deposit_ts = {}
    acct_deposit_count = defaultdict(int)
    acct_withdrawal_count = defaultdict(int)
    acct_deposit_total = defaultdict(float)
    acct_withdrawal_total = defaultdict(float)
    acct_merchants = defaultdict(set)
    acct_channels = defaultdict(set)
    # Deques storing strictly prior (timestamp_seconds, amt, is_outflow)
    acct_recent_24h = defaultdict(deque)

    merchant_count = defaultdict(int)
    category_count = defaultdict(int)

    # Preallocate feature arrays
    hour_arr = np.zeros(n, dtype=int)
    day_arr = np.zeros(n, dtype=int)
    dow_arr = np.zeros(n, dtype=int)
    month_arr = np.zeros(n, dtype=int)
    is_night_arr = np.zeros(n, dtype=int)

    is_deposit_arr = np.zeros(n, dtype=int)
    is_withdrawal_arr = np.zeros(n, dtype=int)
    is_transfer_arr = np.zeros(n, dtype=int)
    is_payment_arr = np.zeros(n, dtype=int)
    is_outflow_arr = np.zeros(n, dtype=int)
    signed_amt_arr = np.zeros(n, dtype=float)

    prior_tx_count_arr = np.zeros(n, dtype=int)
    prior_amt_mean_arr = np.zeros(n, dtype=float)
    prior_amt_std_arr = np.zeros(n, dtype=float)
    prior_amt_max_arr = np.zeros(n, dtype=float)
    amt_to_avg_ratio_arr = np.zeros(n, dtype=float)
    amt_zscore_arr = np.zeros(n, dtype=float)
    is_high_value_arr = np.zeros(n, dtype=int)

    prior_deposit_count_arr = np.zeros(n, dtype=int)
    prior_withdrawal_count_arr = np.zeros(n, dtype=int)
    prior_deposit_total_arr = np.zeros(n, dtype=float)
    prior_withdrawal_total_arr = np.zeros(n, dtype=float)
    dep_to_wd_ratio_arr = np.zeros(n, dtype=float)
    wd_after_dep_hours_arr = np.zeros(n, dtype=float)
    balance_drain_ratio_arr = np.zeros(n, dtype=float)
    is_rapid_drain_arr = np.zeros(n, dtype=int)

    time_diff_hours_arr = np.zeros(n, dtype=float)
    acct_age_hours_arr = np.zeros(n, dtype=float)
    tx_count_1h_arr = np.zeros(n, dtype=int)
    tx_count_24h_arr = np.zeros(n, dtype=int)
    prior_outflow_count_24h_arr = np.zeros(n, dtype=int)
    prior_outflow_amt_24h_arr = np.zeros(n, dtype=float)
    amt_to_24h_avg_ratio_arr = np.zeros(n, dtype=float)

    is_new_merchant_arr = np.zeros(n, dtype=int)
    is_new_channel_arr = np.zeros(n, dtype=int)
    merchant_prior_count_arr = np.zeros(n, dtype=int)
    category_prior_count_arr = np.zeros(n, dtype=int)

    # Extract raw columns as arrays for fast, clean single-pass causal scan
    timestamps = df_work["trans_date_trans_time"] if "trans_date_trans_time" in df_work.columns else None
    ts_secs = (timestamps.astype("int64") // 10**9).to_numpy() if timestamps is not None else np.arange(n, dtype=np.int64) * 60
    cc_vals = df_work["cc_num"].astype(str).to_numpy()
    tx_types = df_work["transaction_type"].astype(str).str.lower().to_numpy()
    ch_vals = df_work["channel"].astype(str).to_numpy()
    merch_vals = df_work["merchant"].astype(str).to_numpy()
    cat_vals = df_work["category"].astype(str).to_numpy()
    amt_vals = df_work["amt"].astype(float).to_numpy()
    bal_before_vals = df_work["balance_before"].astype(float).to_numpy()

    if timestamps is not None:
        hour_arr = timestamps.dt.hour.to_numpy()
        day_arr = timestamps.dt.day.to_numpy()
        dow_arr = timestamps.dt.dayofweek.to_numpy()
        month_arr = timestamps.dt.month.to_numpy()
        is_night_arr = ((hour_arr >= 0) & (hour_arr <= 5)).astype(int)

    for i in range(n):
        acct = cc_vals[i]
        t_sec = int(ts_secs[i])
        tx_type = tx_types[i]
        ch = ch_vals[i]
        merch = merch_vals[i]
        cat = cat_vals[i]
        amt = float(amt_vals[i])
        bal_before = max(0.0, float(bal_before_vals[i]))

        is_dep = 1 if tx_type == "deposit" else 0
        is_wd = 1 if tx_type == "withdrawal" else 0
        is_trf = 1 if tx_type == "transfer" else 0
        is_pay = 1 if tx_type == "payment" else 0
        is_out = 0 if is_dep else 1

        is_deposit_arr[i] = is_dep
        is_withdrawal_arr[i] = is_wd
        is_transfer_arr[i] = is_trf
        is_payment_arr[i] = is_pay
        is_outflow_arr[i] = is_out
        signed_amt_arr[i] = amt if is_dep else -amt

        # --- READ ONLY STRICTLY PRE-TRANSACTION STATE ---
        prev_cnt = acct_count[acct]
        prev_mean, prev_std = _running_mean_std(prev_cnt, acct_sum[acct], acct_sum_sq[acct])
        prev_max = acct_max[acct] if prev_cnt > 0 else 0.0

        prior_tx_count_arr[i] = prev_cnt
        prior_amt_mean_arr[i] = prev_mean
        prior_amt_std_arr[i] = prev_std
        prior_amt_max_arr[i] = prev_max

        if prev_cnt > 0 and prev_mean > 0:
            ratio = amt / prev_mean
        else:
            ratio = 1.0
        amt_to_avg_ratio_arr[i] = min(ratio, 50.0)

        if prev_std > 1e-6:
            z = (amt - prev_mean) / prev_std
        else:
            z = 0.0
        amt_zscore_arr[i] = float(np.clip(z, -10.0, 20.0))
        is_high_value_arr[i] = 1 if (prev_cnt >= 2 and prev_std > 0 and amt > prev_mean + 2.0 * prev_std) else 0

        # Deposit / withdrawal running history (strictly prior)
        p_dep_cnt = acct_deposit_count[acct]
        p_wd_cnt = acct_withdrawal_count[acct]
        p_dep_tot = acct_deposit_total[acct]
        p_wd_tot = acct_withdrawal_total[acct]
        prior_deposit_count_arr[i] = p_dep_cnt
        prior_withdrawal_count_arr[i] = p_wd_cnt
        prior_deposit_total_arr[i] = p_dep_tot
        prior_withdrawal_total_arr[i] = p_wd_tot
        dep_to_wd_ratio_arr[i] = min((p_dep_tot + 1.0) / (p_wd_tot + 1.0), 50.0)

        if is_out and acct in acct_last_deposit_ts:
            wd_after_dep_h = max(0.0, (t_sec - acct_last_deposit_ts[acct]) / 3600.0)
        else:
            wd_after_dep_h = 999.0
        wd_after_dep_hours_arr[i] = min(wd_after_dep_h, 999.0)

        if is_out:
            drain = amt / max(bal_before, 1.0)
            drain = min(drain, 5.0)
        else:
            drain = 0.0
        balance_drain_ratio_arr[i] = drain
        is_rapid_drain_arr[i] = 1 if (is_out and drain >= 0.70 and wd_after_dep_h <= 6.0) else 0

        # Timing & rolling velocity (strictly prior transactions in window)
        if acct in acct_last_ts:
            time_diff_hours_arr[i] = max(0.0, (t_sec - acct_last_ts[acct]) / 3600.0)
        else:
            time_diff_hours_arr[i] = 0.0

        if acct in acct_first_ts:
            acct_age_hours_arr[i] = max(0.0, (t_sec - acct_first_ts[acct]) / 3600.0)
        else:
            acct_age_hours_arr[i] = 0.0

        dq = acct_recent_24h[acct]
        cutoff_24h = t_sec - 86400
        while dq and dq[0][0] < cutoff_24h:
            dq.popleft()

        cutoff_1h = t_sec - 3600
        c1h = 0
        c24h = len(dq)
        out24_cnt = 0
        out24_amt = 0.0
        sum24_amt = 0.0
        for pts, pamt, pout in dq:
            sum24_amt += pamt
            if pts >= cutoff_1h:
                c1h += 1
            if pout:
                out24_cnt += 1
                out24_amt += pamt

        tx_count_1h_arr[i] = c1h
        tx_count_24h_arr[i] = c24h
        prior_outflow_count_24h_arr[i] = out24_cnt
        prior_outflow_amt_24h_arr[i] = out24_amt
        if c24h > 0 and sum24_amt > 0:
            amt_to_24h_avg_ratio_arr[i] = min(amt / (sum24_amt / c24h), 50.0)
        else:
            amt_to_24h_avg_ratio_arr[i] = 1.0

        # Novelty & unsupervised entity popularity (strictly prior)
        is_new_merchant_arr[i] = 0 if merch in acct_merchants[acct] else 1
        is_new_channel_arr[i] = 0 if ch in acct_channels[acct] else 1
        merchant_prior_count_arr[i] = merchant_count[merch]
        category_prior_count_arr[i] = category_count[cat]

        # --- UPDATE STATE WITH CURRENT TRANSACTION (ONLY FOR FUTURE ROWS) ---
        acct_count[acct] += 1
        acct_sum[acct] += amt
        acct_sum_sq[acct] += amt * amt
        if amt > acct_max[acct]:
            acct_max[acct] = amt
        if acct not in acct_first_ts:
            acct_first_ts[acct] = t_sec
        acct_last_ts[acct] = t_sec

        if is_dep:
            acct_deposit_count[acct] += 1
            acct_deposit_total[acct] += amt
            acct_last_deposit_ts[acct] = t_sec
        elif is_wd or is_trf or is_pay:
            acct_withdrawal_count[acct] += 1
            acct_withdrawal_total[acct] += amt

        dq.append((t_sec, amt, is_out))
        acct_merchants[acct].add(merch)
        acct_channels[acct].add(ch)
        merchant_count[merch] += 1
        category_count[cat] += 1

    # Attach engineered columns
    feature_cols = {
        "hour": hour_arr,
        "day": day_arr,
        "day_of_week": dow_arr,
        "month": month_arr,
        "is_night_tx": is_night_arr,
        "is_deposit": is_deposit_arr,
        "is_withdrawal": is_withdrawal_arr,
        "is_transfer": is_transfer_arr,
        "is_payment": is_payment_arr,
        "is_outflow": is_outflow_arr,
        "signed_amt": signed_amt_arr,
        "prior_tx_count": prior_tx_count_arr,
        "prior_amt_mean": prior_amt_mean_arr,
        "prior_amt_std": prior_amt_std_arr,
        "prior_amt_max": prior_amt_max_arr,
        "amt_to_avg_ratio": amt_to_avg_ratio_arr,
        "amt_zscore": amt_zscore_arr,
        "is_high_value": is_high_value_arr,
        "prior_deposit_count": prior_deposit_count_arr,
        "prior_withdrawal_count": prior_withdrawal_count_arr,
        "prior_deposit_total": prior_deposit_total_arr,
        "prior_withdrawal_total": prior_withdrawal_total_arr,
        "prior_deposit_to_withdrawal_ratio": dep_to_wd_ratio_arr,
        "withdrawal_after_deposit_hours": wd_after_dep_hours_arr,
        "balance_drain_ratio": balance_drain_ratio_arr,
        "is_rapid_drain": is_rapid_drain_arr,
        "time_diff_hours": time_diff_hours_arr,
        "acct_age_hours": acct_age_hours_arr,
        "tx_count_1h": tx_count_1h_arr,
        "tx_count_24h": tx_count_24h_arr,
        "prior_outflow_count_24h": prior_outflow_count_24h_arr,
        "prior_outflow_amt_24h": prior_outflow_amt_24h_arr,
        "amt_to_24h_avg_ratio": amt_to_24h_avg_ratio_arr,
        "is_new_merchant_for_acct": is_new_merchant_arr,
        "is_new_channel_for_acct": is_new_channel_arr,
        "merchant_prior_tx_count": merchant_prior_count_arr,
        "category_prior_tx_count": category_prior_count_arr,
    }
    for col_name, values in feature_cols.items():
        df_work[col_name] = values

    # Guarantee no NaNs in numeric columns
    numeric_cols = df_work.select_dtypes(include=[np.number]).columns
    df_work[numeric_cols] = df_work[numeric_cols].fillna(0)

    return df_work
