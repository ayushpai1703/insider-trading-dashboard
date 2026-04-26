import streamlit as st
import pandas as pd

st.set_page_config(layout="wide")

st.title("🚨 Insider Trading Detection Dashboard")

df = pd.read_csv("processed_data.csv")

# Top risky messages
st.subheader("🔥 Top Suspicious Communications")
st.dataframe(df.sort_values(by="risk_score", ascending=False).head(10))

# Risk distribution
st.subheader("📊 Risk Score Distribution")
st.bar_chart(df['risk_score'])

# Intent breakdown
st.subheader("🧠 Intent Breakdown")
st.write(df['intent_label'].value_counts())

# Filter
st.subheader("🔍 High Risk Filter")
threshold = st.slider("Risk Threshold", 0.0, 1.0, 0.5)
filtered = df[df['risk_score'] > threshold]
st.dataframe(filtered)