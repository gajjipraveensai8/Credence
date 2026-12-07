"""Group-level outcome diagnostics using held-out demographic attributes."""
from __future__ import annotations

import numpy as np
import pandas as pd


def fairness_report(demographics: pd.DataFrame, y_true, probabilities, threshold: float = 0.5) -> dict:
    y = np.asarray(y_true, dtype=int)
    pred = (np.asarray(probabilities) >= threshold).astype(int)
    report = {}
    for attribute in demographics.columns:
        groups = {}
        values = demographics[attribute].reset_index(drop=True)
        for value in sorted(values.dropna().unique()):
            mask = (values == value).to_numpy()
            if mask.sum() == 0:
                continue
            groups[str(value)] = {
                "count": int(mask.sum()),
                "positive_prediction_rate": float(pred[mask].mean()),
                "observed_default_rate": float(y[mask].mean()),
                "true_positive_rate": float(pred[mask][y[mask] == 1].mean())
                if np.any(y[mask] == 1) else None,
                "false_positive_rate": float(pred[mask][y[mask] == 0].mean())
                if np.any(y[mask] == 0) else None,
            }
        rates = [item["positive_prediction_rate"] for item in groups.values()]
        report[attribute] = {
            "groups": groups,
            "demographic_parity_difference": float(max(rates) - min(rates)) if len(rates) > 1 else None,
            "demographic_parity_ratio": float(min(rates) / max(rates)) if len(rates) > 1 and max(rates) else None,
        }
    return report
