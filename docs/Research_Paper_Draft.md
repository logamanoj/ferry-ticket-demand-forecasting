# Short-Term Ferry Ticket Demand Forecasting & Predictive Decision Support System for Toronto Island Park Operations

**Author:** [Your Full Name]  
**Affiliation:** Machine Learning Intern, Unified Mentor  
**Date:** [Insert Date]  
**Dataset Source:** City of Toronto Open Data Portal — [Toronto Island Ferry Ticket Counts](https://open.toronto.ca/dataset/toronto-island-ferry-ticket-counts/)

---

## Abstract
Public ferry operations serving Toronto Island Park generate high-frequency, 15-minute interval ticket sales and redemption records, yet daily vessel dispatch and dockside staffing frequently remain reactive. This study presents an end-to-end Short-Term Ferry Ticket Demand Forecasting and Predictive Decision Support System (PDSS) that converts historical transaction logs into actionable 15-minute, 30-minute, 1-hour, and 2-hour operational forecasts. Using strictly causal lag, rolling, and cyclical calendar features evaluated under a chronological 80/20 train-test split, we benchmark Random Forest, Gradient Boosting, and XGBoost regressors against a Naive Persistence baseline. Empirical 95% prediction intervals quantify forecast uncertainty to power automated surge-preparedness alerts in an interactive Streamlit web application.

## 1. Introduction & Problem Statement
Ferry terminals experience sharp intraday demand swings driven by commuter schedules, weekend leisure peaks, and seasonal tourism. Reactive staffing leads to dock congestion, boarding delays, and safety bottlenecks during sudden surges, while over-provisioning wastes vessel fuel and crew hours during off-peak troughs. The objective of this project is to predict short-term ticket demand (`Sales Count` and `Redemption Count`) across 15-minute to 2-hour horizons and expose those forecasts through a real-time decision dashboard for Toronto Parks, Forestry & Recreation stakeholders.

## 2. Dataset Description
The dataset is sourced from the City of Toronto Open Data Portal (*Toronto Island Ferry Ticket Counts*). Each record represents a 15-minute aggregation containing:
- `_id`: Unique record identifier
- `Timestamp`: 15-minute interval timestamp (`YYYY-MM-DD HH:MM:SS`)
- `Redemption Count`: Number of tickets redeemed for boarding
- `Sales Count`: Number of tickets sold

Preprocessing standardizes timestamps, aggregates duplicate intervals, clips negative anomalies, and reindexes onto a uniform 15-minute grid where missing intervals represent zero ticket activity.

## 3. Methodology
1. **Leakage-Free Temporal Splitting:** Data is partitioned strictly chronologically (first 80% training, final 20% testing) without shuffling.
2. **Feature Engineering:**
   - Cyclical encodings (`sin`/`cos`) of hour-of-day, day-of-week, and month plus weekend indicators.
   - Causal lag features (`t`, `t-15m`, `t-30m`, `t-1h`, `t-2h`, `t-24h`) for both Sales and Redemptions.
   - Rolling mean, standard deviation, and maximum over 1-hour, 2-hour, and 24-hour lookback windows.
3. **Model Benchmarking:** Naive Persistence Baseline, Random Forest Regressor, Gradient Boosting Regressor, and XGBoost Regressor trained per horizon.
4. **Uncertainty Quantification:** Empirical 95% prediction intervals constructed from the 2.5th and 97.5th percentiles of training residuals.

## 4. Experimental Results
*Run `python src/train_models.py --data data/ferry_tickets.csv` and populate your exact metrics from `models/metrics_summary.json` below:*

| Horizon | Best Model | MAE | RMSE | $R^2$ | sMAPE (%) | 95% PI Coverage (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| 15 min | [Insert Model] | [MAE] | [RMSE] | [R2] | [sMAPE] | [Coverage] |
| 30 min | [Insert Model] | [MAE] | [RMSE] | [R2] | [sMAPE] | [Coverage] |
| 1 hour | [Insert Model] | [MAE] | [RMSE] | [R2] | [sMAPE] | [Coverage] |
| 2 hours | [Insert Model] | [MAE] | [RMSE] | [R2] | [sMAPE] | [Coverage] |

## 5. Predictive Decision Support System (Streamlit App)
The deployed Streamlit application enables operators to upload updated CSV exports, toggle between `Sales Count` and `Redemption Count`, select forecast horizons, configure dock capacity surge thresholds, inspect 95% confidence bands, and review a stakeholder executive summary.

## 6. Conclusion & Future Work
Integrating short-term machine learning forecasts with uncertainty-aware surge thresholds enables proactive vessel staging and safer crowd management. Future extensions include incorporating real-time weather feeds, public holiday calendars, and special Toronto Island event schedules to further reduce peak miss rates.
