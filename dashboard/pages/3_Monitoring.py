"""Scoring activity and model monitoring."""
import os

import requests
import streamlit as st

st.title("Prediction monitoring")
api_url = os.getenv("CREDENCE_API_URL", "http://localhost:8000")
try:
    snapshot = requests.get(f"{api_url}/monitoring", timeout=3).json()
    if snapshot.get("prediction_count", 0) == 0:
        st.info("No predictions have been logged yet.")
    cols = st.columns(3)
    cols[0].metric("Predictions", snapshot.get("prediction_count", 0))
    cols[1].metric("Mean estimated risk", "—" if snapshot.get("mean_default_probability") is None else f"{snapshot['mean_default_probability']:.1%}")
    cols[2].metric("High-risk share", "—" if snapshot.get("high_risk_share") is None else f"{snapshot['high_risk_share']:.1%}")
    st.caption(f"Latest scored: {snapshot.get('latest_prediction_at') or '—'}")
    st.caption("Input drift and delayed-label performance monitoring require production data and are not inferred here.")
except requests.RequestException as exc:
    st.error(f"Monitoring service unavailable: {exc}")
