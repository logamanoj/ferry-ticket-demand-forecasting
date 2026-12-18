# Video Recording Scripts for Unified Mentor Submission

## 1. Project Explanation Video Script (3–4 Minutes)
1. **Intro (20s):** "Hi, I'm [Your Name], a Machine Learning Intern at Unified Mentor. Today I'm presenting my project: *Short-Term Ferry Ticket Demand Forecasting & Predictive Decision Support System* for Toronto Island Park Ferry Operations."
2. **Problem & Dataset (40s):** Explain that Toronto Island Ferry data is recorded every 15 minutes (`Timestamp`, `Redemption Count`, `Sales Count`), and reactive staffing causes bottlenecks during sudden surges. Show the CSV and the Toronto Open Data source.
3. **Methodology & Code Walkthrough (60s):** Briefly show `src/data_preprocessing.py` (15-min resampling, cyclical time encodings, lag/rolling features) and `src/train_models.py` (strict chronological 80/20 split, comparing Naive Baseline, Random Forest, Gradient Boosting, and XGBoost across 15m, 30m, 1h, and 2h horizons).
4. **Live Streamlit Demo (90s):** Open your deployed Streamlit URL. Upload the CSV, switch between horizons (15 min to 2 hours), adjust the Surge Alert Threshold slider to show the automated safety alert banner, and walk through the Forecast Plot, Hourly Heatmap, Feature Importance, and Government Executive Summary tabs.
5. **Wrap-Up (20s):** Summarize your top model's MAE/RMSE improvement over the naive baseline and thank the reviewers.

## 2. Internship Experience & Feedback Video Script (1–2 Minutes)
1. **Introduction:** Name, role (Machine Learning Intern), and internship period.
2. **Key Learnings:** Working with real-world high-frequency time-series data, preventing temporal data leakage, building uncertainty-aware forecasts, and deploying an interactive Streamlit decision support app.
3. **Feedback & Appreciation:** Share what you appreciated about the project structure and how it prepared you for production ML roles.
