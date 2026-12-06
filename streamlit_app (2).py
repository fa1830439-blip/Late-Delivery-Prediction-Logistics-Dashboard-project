import streamlit as st
import pandas as pd
import plotly.express as px
import joblib

st.set_page_config(page_title="Late Delivery Prediction Dashboard", layout="wide")
st.title("Late Delivery Prediction & Logistics Dashboard")
st.caption("Sample demonstration dashboard. Replace the sample CSV with real order-level data before business use.")

@st.cache_data
def load_data():
    return pd.read_csv("data/late_delivery_orders.csv")

@st.cache_resource
def load_model():
    return joblib.load("models/best_late_delivery_model.pkl")

df = load_data()
model = load_model()

FEATURES = [
    "carrier", "shipping_mode", "origin_city", "destination_city",
    "destination_province", "product_category", "order_value_pkr",
    "weight_kg", "distance_km", "order_hour", "is_weekend",
    "holiday_season", "promised_lead_days"
]

df["promised_lead_days"] = (pd.to_datetime(df["promised_delivery_date"]) - pd.to_datetime(df["order_date"])).dt.days
df["predicted_late_probability"] = model.predict_proba(df[FEATURES])[:, 1]

def tier(p):
    if p >= 0.75: return "Critical"
    if p >= 0.50: return "High"
    if p >= 0.25: return "Medium"
    return "Low"

df["risk_tier"] = df["predicted_late_probability"].apply(tier)

st.sidebar.header("Filters")
carrier = st.sidebar.multiselect("Carrier", options=sorted(df["carrier"].unique()), default=sorted(df["carrier"].unique()))
mode = st.sidebar.multiselect("Shipping Mode", options=sorted(df["shipping_mode"].unique()), default=sorted(df["shipping_mode"].unique()))
province = st.sidebar.multiselect("Destination Province", options=sorted(df["destination_province"].unique()), default=sorted(df["destination_province"].unique()))
threshold = st.sidebar.slider("High-Risk Probability Threshold", 0.10, 0.90, 0.50)

df_filtered = df[df["carrier"].isin(carrier) & df["shipping_mode"].isin(mode) & df["destination_province"].isin(province)]

c1, c2, c3, c4 = st.columns(4)
c1.metric("Orders", len(df_filtered))
c2.metric("Actual Late Rate", f"{df_filtered['is_late'].mean():.1%}")
c3.metric("High-Risk Orders", int((df_filtered['predicted_late_probability'] >= threshold).sum()))
c4.metric("Average Order Value", f"PKR {df_filtered['order_value_pkr'].mean():,.0f}")

st.subheader("Late Delivery Rate by Carrier")
fig1 = px.bar(df_filtered.groupby("carrier")["is_late"].mean().reset_index(), x="carrier", y="is_late", color="carrier", title="Actual Late Delivery Rate by Carrier")
fig1.update_layout(yaxis_tickformat=".0%")
st.plotly_chart(fig1, use_container_width=True)

st.subheader("Predicted Late Delivery Risk by Shipping Mode")
fig2 = px.box(df_filtered, x="shipping_mode", y="predicted_late_probability", color="shipping_mode", title="Predicted Late Delivery Probability by Shipping Mode")
st.plotly_chart(fig2, use_container_width=True)

st.subheader("High-Risk Orders for Operations Review")
high_risk = df_filtered[df_filtered["predicted_late_probability"] >= threshold].sort_values("predicted_late_probability", ascending=False)
st.dataframe(high_risk[["order_id", "carrier", "shipping_mode", "destination_city", "order_value_pkr", "predicted_late_probability", "risk_tier", "is_late"]], use_container_width=True)

st.info("Recommendation: review high-risk orders before dispatch, prioritize proactive customer communication, and investigate carriers or routes with repeated delays.")
