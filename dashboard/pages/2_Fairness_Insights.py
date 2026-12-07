"""Group fairness diagnostics from the held-out model evaluation."""
import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

st.title("Fairness diagnostics")
st.caption("Demographic attributes were excluded from model inputs and retained only for this held-out audit.")
path = Path("reports/fairness.json")
if not path.exists():
    st.info("No fairness artifact exists yet. Run `python scripts/train.py`.")
else:
    report = json.loads(path.read_text(encoding="utf-8"))
    for attribute, result in report.items():
        st.subheader(attribute.replace("_", " ").title())
        st.write({
            "Demographic parity difference": result.get("demographic_parity_difference"),
            "Demographic parity ratio": result.get("demographic_parity_ratio"),
        })
        groups = result.get("groups", {})
        if groups:
            frame = pd.DataFrame(groups).T.reset_index(names="Group")
            st.plotly_chart(px.bar(frame, x="Group", y="positive_prediction_rate",
                                   title="Positive prediction rate by group"), use_container_width=True)
    st.warning("These are descriptive disparities on one test split, not a legal determination or causal analysis.")
