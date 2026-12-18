"""Interactive Streamlit Predictive Decision Support System (PDSS)
for Toronto Island Ferry Ticket Demand Forecasting.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.data_preprocessing import create_features, load_and_clean_data

st.set_page_config(
    page_title="Ferry Ticket Demand Forecasting & PDSS",
    page_icon="⛴️",
    layout="wide",
)

HORIZON_MAP = {
    "15 Minutes Ahead (t+1)": 1,
    "30 Minutes Ahead (t+2)": 2,
    "1 Hour Ahead (t+4)": 4,
    "2 Hours Ahead (t+8)": 8,
}


@st.cache_data
def generate_demo_dataset(days: int = 30) -> pd.DataFrame:
    """Create a clearly labeled synthetic demo dataset if the user hasn't uploaded the CSV yet."""
    rng = np.random.default_rng(42)
    timestamps = pd.date_range(end="2025-12-21 22:30:00", periods=days * 96, freq="15min")
    hours = timestamps.hour + timestamps.minute / 60.0
    is_weekend = (timestamps.dayofweek >= 5).astype(float)

    # Simulate realistic daytime ferry demand peaks (morning & afternoon)
    morning_peak = np.exp(-0.5 * ((hours - 11.0) / 2.0) ** 2)
    afternoon_peak = np.exp(-0.5 * ((hours - 16.0) / 2.2) ** 2)
    operating_mask = (hours >= 6.5) & (hours <= 22.5)

    base = (25 * morning_peak + 35 * afternoon_peak) * (1.0 + 0.45 * is_weekend) * operating_mask
    sales = np.maximum(0, rng.poisson(np.maximum(base, 0.2))).astype(int)
    redemptions = np.maximum(0, np.round(sales * rng.uniform(0.75, 1.25, size=len(sales)))).astype(int)

    return pd.DataFrame(
        {
            "_id": np.arange(1, len(timestamps) + 1),
            "Timestamp": timestamps,
            "Redemption Count": redemptions,
            "Sales Count": sales,
        }
    )


@st.cache_resource
def fit_dashboard_models(
    df: pd.DataFrame,
    target_col: str,
    horizon_steps: int,
    model_choice: str,
) -> dict:
    """Train selected model + naive baseline chronologically and return predictions & metrics."""
    # Limit to most recent 20,000 intervals (~7 months) in interactive mode for fast cloud execution
    recent_df = df.tail(20000).reset_index(drop=True)
    supervised, feature_cols = create_features(recent_df, target_col=target_col, horizon_steps=horizon_steps)

    split_idx = int(len(supervised) * 0.8)
    train_df = supervised.iloc[:split_idx]
    test_df = supervised.iloc[split_idx:].copy()

    X_train, y_train = train_df[feature_cols], train_df["y_target"].values
    X_test, y_test = test_df[feature_cols], test_df["y_target"].values

    if model_choice == "Random Forest":
        model = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)
    else:
        model = GradientBoostingRegressor(n_estimators=150, learning_rate=0.05, max_depth=5, random_state=42)

    model.fit(X_train, y_train)
    train_pred = np.clip(model.predict(X_train), 0, None)
    test_pred = np.clip(model.predict(X_test), 0, None)

    residuals = y_train - train_pred
    q_low, q_high = np.quantile(residuals, [0.025, 0.975])

    test_df["Predicted"] = test_pred
    test_df["Lower_95"] = np.clip(test_pred + q_low, 0, None)
    test_df["Upper_95"] = np.clip(test_pred + q_high, 0, None)
    test_df["Naive_Baseline"] = test_df["target_lag_0"].values

    metrics = {
        "MAE": mean_absolute_error(y_test, test_pred),
        "RMSE": float(np.sqrt(mean_squared_error(y_test, test_pred))),
        "R2": r2_score(y_test, test_pred),
        "Baseline_MAE": mean_absolute_error(y_test, test_df["Naive_Baseline"].values),
        "PI95_Coverage": float(
            np.mean((y_test >= test_df["Lower_95"]) & (y_test <= test_df["Upper_95"])) * 100
        ),
    }

    # Feature importance
    importances = pd.DataFrame(
        {"Feature": feature_cols, "Importance": model.feature_importances_}
    ).sort_values("Importance", ascending=False)

    return {
        "test_df": test_df,
        "metrics": metrics,
        "importances": importances,
        "latest_pred": float(test_pred[-1]),
        "latest_upper": float(test_df["Upper_95"].iloc[-1]),
        "latest_actual": float(y_test[-1]),
    }


# --- Sidebar Controls ---
st.sidebar.title("⛴️ Operations Control")
uploaded_file = st.sidebar.file_uploader(
    "Upload Toronto Ferry CSV",
    type=["csv"],
    help="Download from open.toronto.ca (columns: _id, Timestamp, Redemption Count, Sales Count)",
)

default_csv = Path("data/ferry_tickets.csv")
is_demo = False

if uploaded_file is not None:
    df = load_and_clean_data(uploaded_file)
elif default_csv.exists():
    df = load_and_clean_data(default_csv)
else:
    is_demo = True
    df = load_and_clean_data(generate_demo_dataset())

target_col = st.sidebar.selectbox("Forecast Target", ["Sales Count", "Redemption Count"])
horizon_label = st.sidebar.selectbox("Forecast Horizon", list(HORIZON_MAP.keys()))
horizon_steps = HORIZON_MAP[horizon_label]
model_choice = st.sidebar.selectbox("Forecasting Model", ["Gradient Boosting", "Random Forest"])
surge_threshold = st.sidebar.slider(
    "Surge Alert Threshold (tickets / 15 min)",
    min_value=10,
    max_value=500,
    value=40,
    step=5,
)

# --- Main Header ---
st.title("Short-Term Ferry Ticket Demand Forecasting & Predictive Decision Support System")
st.caption(
    "Transforming 15-minute historical ticket sales & redemption data into forward-looking operational intelligence "
    "for Toronto Island Park Ferry Operations."
)

if is_demo:
    st.warning(
        "Running in **Synthetic Demo Mode** because `data/ferry_tickets.csv` was not found. "
        "Upload the official Toronto Island Ferry Ticket Counts CSV in the sidebar for live historical analysis."
    )

with st.spinner("Training forecasting model on chronological split..."):
    output = fit_dashboard_models(df, target_col, horizon_steps, model_choice)

test_df = output["test_df"]
metrics = output["metrics"]
latest_pred = output["latest_pred"]
latest_upper = output["latest_upper"]

# --- Operational Decision Banner ---
if latest_upper >= surge_threshold:
    risk_status = "HIGH SURGE RISK"
    st.error(
        f"🚨 **{risk_status}** — Forecasted upper bound ({latest_upper:.0f} tickets / 15 min) exceeds "
        f"the operational threshold ({surge_threshold}). Recommended action: Stage standby vessel, "
        f"open overflow boarding lanes, and increase dockside safety personnel."
    )
elif latest_pred >= surge_threshold * 0.75:
    risk_status = "ELEVATED DEMAND"
    st.warning(
        f"⚠️ **{risk_status}** — Forecasted demand ({latest_pred:.0f} tickets / 15 min) is approaching "
        f"threshold ({surge_threshold}). Recommended action: Pre-position ticket scanning staff."
    )
else:
    risk_status = "NORMAL OPERATIONS"
    st.success(
        f"✅ **{risk_status}** — Forecasted demand ({latest_pred:.0f} tickets / 15 min) is well within "
        f"standard capacity ({surge_threshold}). Standard ferry schedule sufficient."
    )

# --- KPI Row ---
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Next Forecast", f"{latest_pred:.1f}", f"95% Upper: {latest_upper:.1f}")
c2.metric("Model MAE", f"{metrics['MAE']:.2f}", f"vs Naive: {metrics['Baseline_MAE']:.2f}")
c3.metric("Model RMSE", f"{metrics['RMSE']:.2f}")
c4.metric("R² Score", f"{metrics['R2']:.3f}")
c5.metric("95% PI Coverage", f"{metrics['PI95_Coverage']:.1f}%")

# --- Tabs ---
tab1, tab2, tab3, tab4 = st.tabs(
    [
        "📈 Forecast & Uncertainty",
        "🗺️ Demand Patterns (EDA)",
        "🔍 Model Explainability",
        "🏛️ Government Executive Summary",
    ]
)

with tab1:
    st.subheader(f"{target_col} — Actual vs. Predicted ({horizon_label})")
    plot_window = st.slider("Intervals to display (most recent test period)", 48, min(1000, len(test_df)), 192)
    view_df = test_df.tail(plot_window)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=view_df["Timestamp"],
            y=view_df["Upper_95"],
            mode="lines",
            line=dict(width=0),
            showlegend=False,
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=view_df["Timestamp"],
            y=view_df["Lower_95"],
            mode="lines",
            line=dict(width=0),
            fill="tonexty",
            fillcolor="rgba(31, 119, 180, 0.2)",
            name="95% Prediction Interval",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=view_df["Timestamp"],
            y=view_df["y_target"],
            mode="lines",
            name="Actual Demand",
            line=dict(color="#111827", width=2),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=view_df["Timestamp"],
            y=view_df["Predicted"],
            mode="lines",
            name=f"{model_choice} Forecast",
            line=dict(color="#2563EB", width=2, dash="dash"),
        )
    )
    fig.add_hline(
        y=surge_threshold,
        line_dash="dot",
        line_color="#DC2626",
        annotation_text="Surge Alert Threshold",
    )
    fig.update_layout(height=460, xaxis_title="Timestamp", yaxis_title=target_col, hovermode="x unified")
    st.plotly_chart(fig, use_container_width=True)

with tab2:
    st.subheader("Average Demand by Hour of Day & Day of Week")
    eda_df = df.copy()
    eda_df["Hour"] = eda_df["Timestamp"].dt.hour
    eda_df["Day"] = eda_df["Timestamp"].dt.day_name()
    day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    pivot = eda_df.pivot_table(index="Day", columns="Hour", values=target_col, aggfunc="mean").reindex(day_order)

    fig_heat = px.imshow(
        pivot,
        aspect="auto",
        color_continuous_scale="YlGnBu",
        labels=dict(x="Hour of Day", y="Day of Week", color=f"Avg {target_col}"),
    )
    fig_heat.update_layout(height=420)
    st.plotly_chart(fig_heat, use_container_width=True)

with tab3:
    st.subheader("Top Predictive Features")
    top_imp = output["importances"].head(12)
    fig_imp = px.bar(
        top_imp.iloc[::-1],
        x="Importance",
        y="Feature",
        orientation="h",
        title=f"Feature Importance ({model_choice})",
    )
    fig_imp.update_layout(height=420)
    st.plotly_chart(fig_imp, use_container_width=True)

with tab4:
    st.subheader("Executive Summary for Government Stakeholders")
    st.markdown(
        f"""
        **Operational Transition:** This Predictive Decision Support System shifts Toronto Island Park ferry
        operations from reactive queue management to proactive, data-driven scheduling using 15-minute
        historical ticket sales and redemption logs.

        **Key Capabilities Delivered:**
        - **Multi-Horizon Short-Term Forecasting:** Predicts passenger demand 15 minutes to 2 hours ahead
          with calibrated 95% uncertainty bands.
        - **Safety Preparedness:** Automated surge alerts trigger whenever predicted upper bounds exceed
          dock capacity thresholds, giving operations leads lead time to stage vessels and crowd-control staff.
        - **Benchmark Accuracy ({horizon_label}):** {model_choice} achieves **MAE = {metrics['MAE']:.2f}**
          compared to the Naive Persistence Baseline (**MAE = {metrics['Baseline_MAE']:.2f}**), with
          **{metrics['PI95_Coverage']:.1f}%** empirical coverage inside the 95% prediction interval.
        """
    )
