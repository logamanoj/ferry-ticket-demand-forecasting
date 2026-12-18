"""Data loading, cleaning, and leakage-free time-series feature engineering."""

from __future__ import annotations

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = ["Timestamp", "Redemption Count", "Sales Count"]


def load_and_clean_data(csv_path_or_buffer) -> pd.DataFrame:
    """Load Toronto Island Ferry CSV, standardize columns, and resample to 15-min grid."""
    df = pd.read_csv(csv_path_or_buffer)
    df.columns = [c.strip() for c in df.columns]

    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}. Found: {list(df.columns)}")

    df["Timestamp"] = pd.to_datetime(df["Timestamp"], errors="coerce")
    df = df.dropna(subset=["Timestamp"]).copy()

    for col in ["Redemption Count", "Sales Count"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).clip(lower=0)

    # Aggregate duplicates at identical timestamps and sort chronologically
    df = (
        df.groupby("Timestamp", as_index=False)[["Redemption Count", "Sales Count"]]
        .sum()
        .sort_values("Timestamp")
        .reset_index(drop=True)
    )

    # Reindex to a uniform 15-minute frequency grid (gaps represent 0 ticket activity)
    full_index = pd.date_range(
        start=df["Timestamp"].min(),
        end=df["Timestamp"].max(),
        freq="15min",
    )
    df = df.set_index("Timestamp").reindex(full_index, fill_value=0).reset_index()
    df = df.rename(columns={"index": "Timestamp"})
    return df


def create_features(
    df: pd.DataFrame,
    target_col: str = "Sales Count",
    horizon_steps: int = 1,
) -> tuple[pd.DataFrame, list[str]]:
    """Build strictly causal lag, rolling, and calendar features for a given horizon.

    Args:
        df: Cleaned 15-minute DataFrame.
        target_col: Column to forecast ('Sales Count' or 'Redemption Count').
        horizon_steps: Number of 15-minute intervals ahead (1=15m, 2=30m, 4=1h, 8=2h).

    Returns:
        (supervised_df, feature_columns)
    """
    data = df.copy()
    other_col = "Redemption Count" if target_col == "Sales Count" else "Sales Count"

    # Calendar & cyclical features
    ts = data["Timestamp"]
    data["hour"] = ts.dt.hour
    data["minute"] = ts.dt.minute
    data["dayofweek"] = ts.dt.dayofweek
    data["month"] = ts.dt.month
    data["is_weekend"] = (data["dayofweek"] >= 5).astype(int)

    time_of_day = data["hour"] + data["minute"] / 60.0
    data["sin_hour"] = np.sin(2 * np.pi * time_of_day / 24.0)
    data["cos_hour"] = np.cos(2 * np.pi * time_of_day / 24.0)
    data["sin_dow"] = np.sin(2 * np.pi * data["dayofweek"] / 7.0)
    data["cos_dow"] = np.cos(2 * np.pi * data["dayofweek"] / 7.0)
    data["sin_month"] = np.sin(2 * np.pi * data["month"] / 12.0)
    data["cos_month"] = np.cos(2 * np.pi * data["month"] / 12.0)

    # Strictly causal lag features (using values available at time t)
    for lag in [0, 1, 2, 4, 8, 96]:
        data[f"target_lag_{lag}"] = data[target_col].shift(lag)
        data[f"other_lag_{lag}"] = data[other_col].shift(lag)

    # Rolling statistics up to time t
    for window in [4, 8, 96]:
        data[f"roll_mean_{window}"] = data[target_col].rolling(window=window).mean()
        data[f"roll_std_{window}"] = data[target_col].rolling(window=window).std().fillna(0)
        data[f"roll_max_{window}"] = data[target_col].rolling(window=window).max()

    # Future target shifted backwards by horizon_steps
    data["y_target"] = data[target_col].shift(-horizon_steps)

    feature_cols = [
        "hour",
        "minute",
        "dayofweek",
        "month",
        "is_weekend",
        "sin_hour",
        "cos_hour",
        "sin_dow",
        "cos_dow",
        "sin_month",
        "cos_month",
        "target_lag_0",
        "target_lag_1",
        "target_lag_2",
        "target_lag_4",
        "target_lag_8",
        "target_lag_96",
        "other_lag_0",
        "other_lag_1",
        "other_lag_4",
        "roll_mean_4",
        "roll_std_4",
        "roll_max_4",
        "roll_mean_8",
        "roll_std_8",
        "roll_max_8",
        "roll_mean_96",
        "roll_std_96",
        "roll_max_96",
    ]

    supervised = data.dropna(subset=feature_cols + ["y_target"]).reset_index(drop=True)
    return supervised, feature_cols
