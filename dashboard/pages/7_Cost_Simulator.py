"""Hypothetical validation-based cost-threshold simulation."""
import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

st.title("Financial cost simulator")
st.warning("Hypothetical costs only. These values are not bank losses or realized savings.")
fn_cost = st.number_input("Illustrative missed-default cost", min_value=0.0, value=5.0)
fp_cost = st.number_input("Illustrative review cost", min_value=0.0, value=1.0)
metrics_path = Path(__file__).resolve().parents[2] / "reports" / "metrics.json"
if not metrics_path.exists():
    st.warning("Run `python scripts/train.py` to generate validation threshold evidence.")
else:
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    comparison = metrics.get("threshold_comparison", {}).get("comparison")
    if comparison:
        frame = pd.DataFrame(comparison)
        validation_size = metrics["split_sizes"]["validation"]
        frame["reconfigured_cost_per_account"] = (
            (frame["false_positives"] * fp_cost + frame["false_negatives"] * fn_cost) /
            validation_size
        )
        st.dataframe(frame, use_container_width=True)
        st.plotly_chart(px.bar(frame, x="strategy", y="reconfigured_cost_per_account",
                               color="strategy"), use_container_width=True)
    st.caption("Cost figures use the validation partition and the saved illustrative 5:1 cost ratio.")
