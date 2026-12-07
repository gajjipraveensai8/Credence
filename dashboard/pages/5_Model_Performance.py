"""Real validation and holdout model metrics."""
import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

st.title("Model performance")
metrics_path = Path(__file__).resolve().parents[2] / "reports" / "metrics.json"
if not metrics_path.exists():
    st.warning("Model metrics are unavailable. Run `python scripts/train.py`.")
else:
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    rows = [{"Model": name, **scores} for name, scores in metrics["validation_metrics"].items()]
    frame = pd.DataFrame(rows)
    st.dataframe(frame, use_container_width=True)
    st.plotly_chart(px.bar(frame, x="Model", y=["roc_auc", "average_precision", "f1"], barmode="group"),
                    use_container_width=True)
    test = metrics["test_metrics"]
    st.subheader("Final holdout metrics")
    st.dataframe(pd.DataFrame([test]), use_container_width=True)
    cm = pd.DataFrame([[test["true_negatives"], test["false_positives"]],
                       [test["false_negatives"], test["true_positives"]]],
                      index=["Actual low", "Actual default"], columns=["Predicted low", "Predicted default"])
    st.subheader("Confusion matrix")
    st.plotly_chart(px.imshow(cm, text_auto=True, aspect="auto", color_continuous_scale="Teal"),
                    use_container_width=True)
