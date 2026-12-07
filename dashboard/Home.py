"""Credence risk analytics dashboard."""
import json
import os
from pathlib import Path

import pandas as pd
import plotly.express as px
import requests
import streamlit as st

st.set_page_config(page_title="Credence | Credit Risk", page_icon="📊", layout="wide")
st.title("Credence · Credit Risk Intelligence")
st.caption("Model outputs are decision support, not a substitute for fair-lending review.")

api_url = os.getenv("CREDENCE_API_URL", "http://localhost:8000")
try:
    metrics = requests.get(f"{api_url}/metrics", timeout=3).json()
    info = requests.get(f"{api_url}/model-info", timeout=3).json()
    cols = st.columns(4)
    test_metrics = metrics.get("test_metrics", {})
    cols[0].metric("Selected model", info.get("model_name", "Unavailable"))
    cols[1].metric("Holdout ROC AUC", f"{test_metrics.get('roc_auc', float('nan')):.3f}" if test_metrics else "—")
    cols[2].metric("Holdout recall", f"{test_metrics.get('recall', float('nan')):.3f}" if test_metrics else "—")
    cols[3].metric("Test records", metrics.get("split_sizes", {}).get("test", "—"))
    st.subheader("Validation comparison")
    rows = []
    for model_name, scores in metrics.get("validation_metrics", {}).items():
        rows.append({"Model": model_name, **{key: scores.get(key) for key in ("roc_auc", "average_precision", "balanced_accuracy", "f1")}})
    if rows:
        chart_data = pd.DataFrame(rows).melt(id_vars="Model", var_name="Metric", value_name="Score")
        st.plotly_chart(px.bar(chart_data, x="Model", y="Score", color="Metric", barmode="group"), use_container_width=True)
    with st.expander("Model card summary"):
        st.write(f"Dataset: {info.get('dataset', 'Not trained')}")
        st.write(f"Decision threshold: {info.get('decision_threshold', '—')}")
        st.write(f"Protected/demographic features excluded from model input: {', '.join(info.get('excluded_demographics', []))}")
except requests.RequestException:
    st.warning(f"API at {api_url} is unavailable. Start it with `python scripts/run_api.py`.")
except (ValueError, KeyError) as exc:
    st.error(f"Could not read model artifacts: {exc}")

st.info("Use the pages in the sidebar for a single application score and fairness/monitoring summaries.")
