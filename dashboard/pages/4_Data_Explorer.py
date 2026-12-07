"""Interactive data exploration from the processed dataset."""
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

st.title("Data explorer")
project_root = Path(__file__).resolve().parents[2]
data_path = project_root / "data" / "processed" / "cleaned_credit_default.csv"

if not data_path.exists():
    st.warning("Processed data is not available. Run `python scripts/train.py` first.")
else:
    data = pd.read_csv(data_path)
    default_rate = data["default"].mean()
    st.metric("Observed default rate", f"{default_rate:.1%}")
    c1, c2 = st.columns(2)
    column = c1.selectbox("Distribution", [c for c in data.select_dtypes("number").columns if c != "default"])
    st.plotly_chart(px.histogram(data, x=column, color="default", barmode="overlay", nbins=50), use_container_width=True)
    corr_column = c2.selectbox("Correlation with default", [c for c in data.select_dtypes("number").columns if c != "default"])
    subset = data[[corr_column, "default"]].copy()
    st.plotly_chart(px.scatter(subset.sample(min(3000, len(subset)), random_state=42), x=corr_column, y="default",
                               trendline="lowess", opacity=0.35), use_container_width=True)
    numeric = data.drop(columns=["sex", "education", "marriage", "age"], errors="ignore").select_dtypes("number")
    st.subheader("Correlation heatmap")
    st.plotly_chart(px.imshow(numeric.corr(), text_auto=False, aspect="auto", color_continuous_scale="Teal"), use_container_width=True)
