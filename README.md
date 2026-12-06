# Late Delivery Prediction & Logistics Dashboard

This project predicts which e-commerce orders are likely to be delivered late and helps operations teams identify high-risk orders, carriers, and shipping modes before dispatch.

**Important:** The included CSV is sample/demo data for demonstrating the project workflow. Replace it with real order-level data from an e-commerce or logistics company before drawing business conclusions.

## Business Problem
Late deliveries increase customer complaints, refunds, support costs, and churn. Operations teams need a simple way to identify high-risk orders early so they can take preventive action.

## Business Question
Which orders are likely to be delivered late, and which carriers, shipping modes, or routes cause the most risk?

## Approach
- Cleaned order-level data and engineered features such as promised lead time, distance, weight, order value, shipping mode, carrier, and holiday season.
- Trained and compared Logistic Regression, Random Forest, and XGBoost (with Gradient Boosting fallback if XGBoost is unavailable).
- Evaluated models using precision, recall, F1-score, ROC-AUC, and confusion matrix.
- Ranked orders by predicted late-delivery probability and assigned risk tiers.
- Built a Streamlit dashboard for operations teams to filter and review high-risk orders.

## Key Outputs
- `output/order_late_delivery_risk_scores.csv` — order-level risk scores.
- `output/late_rate_by_carrier.png` — late rate by carrier.
- `output/late_rate_by_shipping_mode.png` — late rate by shipping mode.
- `output/feature_importance.png` — top drivers of late delivery risk.
- `output/confusion_matrix.png` — model performance.
- Streamlit dashboard for interactive exploration.

## How to Run

```bash
pip install -r requirements.txt
python src/late_delivery_analysis.py
streamlit run dashboard/streamlit_app.py
```

## Limitations
This dashboard is a decision-support tool. It does not prove causation. Results should be validated with recent, real order-level data and updated regularly as delivery patterns change.
