"""Batch portfolio prediction upload."""
import os

import pandas as pd
import plotly.express as px
import requests
import streamlit as st

st.title("Portfolio risk analysis")
api_url = os.getenv("CREDENCE_API_URL", "http://localhost:8000")
uploaded = st.file_uploader("Upload prediction CSV", type=["csv"])
if uploaded:
    frame = pd.read_csv(uploaded)
    if len(frame) > 500:
        st.error("Portfolio uploads are limited to 500 records.")
    else:
        applications = frame.to_dict(orient="records")
        try:
            response = requests.post(f"{api_url}/predict-batch", json={"applications": applications}, timeout=60)
            response.raise_for_status()
            predictions = pd.DataFrame(response.json()["predictions"])
            st.dataframe(predictions, use_container_width=True)
            st.plotly_chart(px.histogram(predictions, x="default_probability", nbins=30,
                                         color="risk_band"), use_container_width=True)
            csv = predictions.to_csv(index=False).encode("utf-8")
            st.download_button("Download prediction report", csv, "credence_predictions.csv", "text/csv")
        except requests.RequestException as exc:
            st.error(f"Prediction service unavailable or rejected the CSV: {exc}")
