#!/usr/bin/env python3
"""
Prepare Bike Sharing dataset artifacts for the RNN notebook.
Mirrors the steps in part-1-data.ipynb and saves processed arrays and preprocessor.
"""
import os
import numpy as np
import pandas as pd
import joblib
import openml
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error


def build_preprocessor(feature_cols, onehot_cols, cyclical_cols):
    def get_numerical_cols(feature_cols):
        return [c for c in feature_cols if c not in onehot_cols and c not in cyclical_cols]

    numerical_cols = get_numerical_cols(feature_cols)
    passthrough = [c for c in feature_cols if c not in numerical_cols]
    return ColumnTransformer(transformers=[
        ("num", StandardScaler(), [feature_cols.index(c) for c in numerical_cols]),
        ("pass", "passthrough", [feature_cols.index(c) for c in passthrough]),
    ])


def main():
    print("Loading dataset from OpenML (44063)...")
    dataset = openml.datasets.get_dataset(44063)
    X, y, categorical_indicator, names = dataset.get_data(dataset_format='dataframe', target=dataset.default_target_attribute)

    df = X.copy()
    df["count"] = y.values

    # cyclical
    df["hour_sin"]  = np.sin(2 * np.pi * df["hour"]  / 24)
    df["hour_cos"]  = np.cos(2 * np.pi * df["hour"]  / 24)
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)
    df = df.drop(columns=["hour", "month"])

    # one-hot
    df = pd.get_dummies(df, columns=["season", "year", "holiday", "workingday", "weather"])

    # simple lags
    df["lagged_count_1h"]    = df["count"].shift(1)
    df["lagged_count_2h"]    = df["count"].shift(2)
    df["lagged_count_3h"]    = df["count"].shift(3)
    df["lagged_count_1d"]    = df["count"].shift(24)
    df["lagged_count_1d_1h"] = df["count"].shift(25)
    df["lagged_count_7d"]    = df["count"].shift(7 * 24)
    df["lagged_count_7d_1h"] = df["count"].shift(7 * 24 + 1)

    # rolling stats
    df["lagged_mean_24h"] = df["count"].shift(1).rolling(24).mean()
    df["lagged_max_24h"]  = df["count"].shift(1).rolling(24).max()
    df["lagged_min_24h"]  = df["count"].shift(1).rolling(24).min()
    df["lagged_mean_7d"]  = df["count"].shift(1).rolling(7 * 24).mean()
    df["lagged_max_7d"]   = df["count"].shift(1).rolling(7 * 24).max()
    df["lagged_min_7d"]   = df["count"].shift(1).rolling(7 * 24).min()

    # drop NA introduced by lags
    df = df.dropna().reset_index(drop=True)

    n = len(df)
    num_train = int(0.70 * n)
    num_val   = int(0.15 * n)
    num_test  = n - num_train - num_val

    print(f"Rows after feature engineering: {n}")
    print(f"Train/Val/Test sizes: {num_train} / {num_val} / {num_test}")

    target_col = "count"
    # determine columns
    simple_lag_cols = [
        "lagged_count_1h", "lagged_count_2h", "lagged_count_3h",
        "lagged_count_1d", "lagged_count_1d_1h",
        "lagged_count_7d", "lagged_count_7d_1h",
    ]

    rolling_stat_cols = [
        "lagged_mean_24h", "lagged_max_24h", "lagged_min_24h",
        "lagged_mean_7d",  "lagged_max_7d",  "lagged_min_7d",
    ]

    onehot_cols = [c for c in df.columns if any(c.startswith(p) for p in ["season_", "year_", "holiday_", "workingday_", "weather_"])]
    cyclical_cols = ["hour_sin", "hour_cos", "month_sin", "month_cos"]

    feature_cols_sklearn = [c for c in df.columns if c != target_col]
    feature_cols_rnn = [c for c in df.columns if c != target_col and c not in simple_lag_cols]

    X_sklearn = df[feature_cols_sklearn].values.astype(np.float32)
    y_all = df[target_col].values.astype(np.float32)

    preprocessor_sklearn = build_preprocessor(feature_cols_sklearn, onehot_cols, cyclical_cols)
    preprocessor_sklearn.fit(X_sklearn[:num_train])
    X_sklearn = preprocessor_sklearn.transform(X_sklearn).astype(np.float32)

    raw_data = df[feature_cols_rnn].values.astype(np.float32)
    preprocessor_rnn = build_preprocessor(feature_cols_rnn, onehot_cols, cyclical_cols)
    preprocessor_rnn.fit(raw_data[:num_train])
    raw_data = preprocessor_rnn.transform(raw_data).astype(np.float32)

    # indices
    train_idx = np.arange(0, num_train)
    val_idx = np.arange(num_train, num_train + num_val)
    test_idx = np.arange(num_train + num_val, len(raw_data))

    # naive baseline
    naive_val_mae = mean_absolute_error(df.loc[val_idx, "count"], df.loc[val_idx, "lagged_count_1h"]) if "lagged_count_1h" in df.columns else np.nan
    naive_test_mae = mean_absolute_error(df.loc[test_idx, "count"], df.loc[test_idx, "lagged_count_1h"]) if "lagged_count_1h" in df.columns else np.nan

    # try training sklearn baseline
    try:
        print("Training HistGradientBoostingRegressor baseline (this may take a moment)...")
        baseline = HistGradientBoostingRegressor(random_state=42)
        baseline.fit(X_sklearn[train_idx], y_all[train_idx])
        gbrt_val_mae = mean_absolute_error(y_all[val_idx], baseline.predict(X_sklearn[val_idx]))
        gbrt_test_mae = mean_absolute_error(y_all[test_idx], baseline.predict(X_sklearn[test_idx]))
    except Exception as e:
        print("Warning: failed to train HistGradientBoostingRegressor:", e)
        gbrt_val_mae = np.nan
        gbrt_test_mae = np.nan

    save_dir = os.path.join("data", "bike_processed")
    os.makedirs(save_dir, exist_ok=True)

    np.save(os.path.join(save_dir, "raw_data.npy"), raw_data)
    np.save(os.path.join(save_dir, "counts.npy"), y_all)
    np.save(os.path.join(save_dir, "train_idx.npy"), train_idx)
    np.save(os.path.join(save_dir, "val_idx.npy"), val_idx)
    np.save(os.path.join(save_dir, "test_idx.npy"), test_idx)
    np.save(os.path.join(save_dir, "naive_mae.npy"), np.array([naive_val_mae, naive_test_mae]))
    joblib.dump(preprocessor_rnn, os.path.join(save_dir, "preprocessor_rnn.pkl"))

    print(f"\nSaved artifacts to {save_dir}")
    for f in sorted(os.listdir(save_dir)):
        print(" ", f)

    print("\nMetrics summary:")
    print(f"Naive — Val MAE: {naive_val_mae:.2f} | Test MAE: {naive_test_mae:.2f}")
    if not np.isnan(gbrt_val_mae):
        print(f"HistGradBoost — Val MAE: {gbrt_val_mae:.2f} | Test MAE: {gbrt_test_mae:.2f}")


if __name__ == '__main__':
    main()
