# Short-Term Ferry Ticket Demand Forecasting & Predictive Decision Support System

A machine learning and time-series forecasting pipeline paired with an interactive Streamlit Predictive Decision Support System (PDSS) for **Toronto Island Park Ferry Operations** (Toronto Parks, Forestry & Recreation).

## Official Dataset
- **Source:** City of Toronto Open Data Portal — [Toronto Island Ferry Ticket Counts](https://open.toronto.ca/dataset/toronto-island-ferry-ticket-counts/)
- **Schema:** `_id`, `Timestamp` (15-minute intervals), `Redemption Count`, `Sales Count`

## Project Structure
```text
ferry_demand_forecasting_project/
├── app.py                        # Interactive Streamlit Decision Support Dashboard
├── requirements.txt              # Python dependencies
├── README.md                     # Project documentation & deployment guide
├── data/
│   └── .gitkeep                  # Place downloaded CSV here as ferry_tickets.csv
├── models/
│   └── .gitkeep                  # Saved trained models & metrics JSON
├── src/
│   ├── data_preprocessing.py     # Cleaning, resampling & leakage-free feature engineering
│   └── train_models.py           # Chronological split, multi-horizon training & KPI evaluation
└── docs/
    ├── Research_Paper_Draft.md   # Structured research paper template
    └── Video_Explanation_Script.md # Walkthrough & feedback video scripts
```

## Quick Start (Local)
1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Download the dataset** from the [City of Toronto Open Data Portal](https://open.toronto.ca/dataset/toronto-island-ferry-ticket-counts/) and save the CSV file to `data/ferry_tickets.csv`.
3. **Train and evaluate models:**
   ```bash
   python src/train_models.py --data data/ferry_tickets.csv --target "Sales Count"
   ```
4. **Launch the Streamlit dashboard:**
   ```bash
   streamlit run app.py
   ```

## Forecasting Methodology
- **Chronological Split:** Strict time-ordered 80% train / 20% test split (no shuffling) to prevent temporal data leakage.
- **Horizons:** 15-minute (`t+1`), 30-minute (`t+2`), 1-hour (`t+4`), and 2-hour (`t+8`) ahead forecasts.
- **Feature Engineering:** Cyclical time encodings (hour, day-of-week, month), weekend indicators, lag features (`15m`, `30m`, `1h`, `2h`, `24h`), and rolling statistics (mean & std).
- **Models Compared:** Naive Persistence Baseline, Random Forest Regressor, Gradient Boosting Regressor, and XGBoost Regressor.
- **KPIs:** MAE, RMSE, $R^2$, sMAPE, 95% Prediction Interval Coverage, and Surge Detection Alerts.

## Deploying to Streamlit Community Cloud
1. Push this folder to a public GitHub repository.
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. Click **New app**, select your repository, branch (`main`), and set **Main file path** to `app.py`.
4. Click **Deploy** to generate your live public Streamlit URL.
