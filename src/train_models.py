"""Train and benchmark short-term ferry demand forecasting models."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

try:
    from xgboost import XGBRegressor

    HAS_XGB = True
except ImportError:
    HAS_XGB = False

from src.data_preprocessing import create_features, load_and_clean_data

HORIZONS = {
    "15_min": 1,
    "30_min": 2,
    "1_hour": 4,
    "2_hours": 8,
}


def compute_kpis(y_true: np.ndarray, y_pred: np.ndarray, residuals_train: np.ndarray) -> dict:
    """Compute regression accuracy, uncertainty band, and peak surge KPIs."""
    y_pred = np.clip(y_pred, 0, None)
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))

    denom = np.abs(y_true) + np.abs(y_pred)
    smape = float(np.mean(np.where(denom == 0, 0.0, 200.0 * np.abs(y_true - y_pred) / denom)))

    # Empirical 95% prediction interval from training/validation residuals
    q_low, q_high = np.quantile(residuals_train, [0.025, 0.975])
    lower = np.clip(y_pred + q_low, 0, None)
    upper = np.clip(y_pred + q_high, 0, None)
    coverage = float(np.mean((y_true >= lower) & (y_true <= upper)) * 100.0)

    # Peak surge detection (top 5% of test demand)
    peak_threshold = float(np.quantile(y_true, 0.95)) if len(y_true) > 20 else float(np.max(y_true))
    peak_mask = y_true >= peak_threshold
    if peak_mask.any() and peak_threshold > 0:
        peak_mae = float(mean_absolute_error(y_true[peak_mask], y_pred[peak_mask]))
    else:
        peak_mae = mae

    return {
        "MAE": round(mae, 3),
        "RMSE": round(rmse, 3),
        "R2": round(r2, 4),
        "sMAPE_pct": round(smape, 2),
        "PI95_Coverage_pct": round(coverage, 2),
        "Peak_MAE": round(peak_mae, 3),
        "Residual_Q025": round(float(q_low), 3),
        "Residual_Q975": round(float(q_high), 3),
    }


def train_and_evaluate(
    df: pd.DataFrame,
    target_col: str = "Sales Count",
    test_ratio: float = 0.2,
    save_dir: Path | None = None,
) -> dict:
    """Train baseline and ML models across all four forecast horizons."""
    results: dict = {"target": target_col, "horizons": {}}

    for label, steps in HORIZONS.items():
        supervised, feature_cols = create_features(df, target_col=target_col, horizon_steps=steps)
        split_idx = int(len(supervised) * (1.0 - test_ratio))
        train_df = supervised.iloc[:split_idx]
        test_df = supervised.iloc[split_idx:]

        X_train, y_train = train_df[feature_cols], train_df["y_target"].values
        X_test, y_test = test_df[feature_cols], test_df["y_target"].values

        # 1. Persistence Baseline (predicts current value at t)
        naive_train_pred = train_df["target_lag_0"].values
        naive_test_pred = test_df["target_lag_0"].values
        horizon_metrics = {
            "Naive_Persistence": compute_kpis(y_test, naive_test_pred, y_train - naive_train_pred)
        }

        models = {
            "Random_Forest": RandomForestRegressor(
                n_estimators=150, max_depth=12, min_samples_leaf=4, random_state=42, n_jobs=-1
            ),
            "Gradient_Boosting": GradientBoostingRegressor(
                n_estimators=200, learning_rate=0.05, max_depth=5, random_state=42
            ),
        }
        if HAS_XGB:
            models["XGBoost"] = XGBRegressor(
                n_estimators=250,
                learning_rate=0.05,
                max_depth=6,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                n_jobs=-1,
            )

        best_name = "Naive_Persistence"
        best_mae = horizon_metrics["Naive_Persistence"]["MAE"]
        best_model = None
        best_res = y_train - naive_train_pred

        for name, model in models.items():
            model.fit(X_train, y_train)
            train_pred = model.predict(X_train)
            test_pred = model.predict(X_test)
            kpis = compute_kpis(y_test, test_pred, y_train - train_pred)
            horizon_metrics[name] = kpis

            if kpis["MAE"] < best_mae:
                best_mae = kpis["MAE"]
                best_name = name
                best_model = model
                best_res = y_train - train_pred

        results["horizons"][label] = {
            "best_model": best_name,
            "train_rows": len(train_df),
            "test_rows": len(test_df),
            "metrics": horizon_metrics,
        }

        if save_dir is not None and best_model is not None:
            save_dir.mkdir(parents=True, exist_ok=True)
            artifact = {
                "model": best_model,
                "model_name": best_name,
                "feature_cols": feature_cols,
                "target_col": target_col,
                "horizon_steps": steps,
                "q_low": float(np.quantile(best_res, 0.025)),
                "q_high": float(np.quantile(best_res, 0.975)),
            }
            joblib.dump(artifact, save_dir / f"best_model_{label}.joblib")

    if save_dir is not None:
        with open(save_dir / "metrics_summary.json", "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Ferry Ticket Demand Forecasting models.")
    parser.add_argument("--data", type=str, default="data/ferry_tickets.csv", help="Path to CSV file")
    parser.add_argument(
        "--target",
        type=str,
        default="Sales Count",
        choices=["Sales Count", "Redemption Count"],
        help="Target column to forecast",
    )
    parser.add_argument("--out", type=str, default="models", help="Directory for saved artifacts")
    args = parser.parse_args()

    df = load_and_clean_data(args.data)
    print(f"Loaded {len(df):,} 15-minute intervals from {df['Timestamp'].min()} to {df['Timestamp'].max()}.")

    results = train_and_evaluate(df, target_col=args.target, save_dir=Path(args.out))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
