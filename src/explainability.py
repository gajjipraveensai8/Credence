"""Model-agnostic explanations that work without optional SHAP dependencies."""
from __future__ import annotations

import numpy as np
import pandas as pd


def global_importance(model, feature_names) -> list[dict]:
    estimator = model.named_steps.get("classifier", model)
    if hasattr(estimator, "feature_importances_"):
        values = np.asarray(estimator.feature_importances_, dtype=float)
    elif hasattr(estimator, "coef_"):
        values = np.abs(np.asarray(estimator.coef_).reshape(-1))
    else:
        return []
    names = list(feature_names)
    return sorted(
        [{"feature": names[i] if i < len(names) else f"feature_{i}", "importance": float(value)}
         for i, value in enumerate(values)],
        key=lambda item: item["importance"], reverse=True,
    )


def explain_prediction(model, row: pd.DataFrame, feature_names) -> dict:
    """Return a local SHAP explanation when available, otherwise a transparent fallback."""
    probability = float(model.predict_proba(row)[:, 1][0])
    result = {
        "default_probability": probability,
        "predicted_default": bool(probability >= 0.5),
        "global_feature_importance": [],
        "local_feature_contributions": [],
        "method": "model coefficients/importances; not a causal explanation",
    }
    try:
        import shap
        classifier = model.named_steps["classifier"]
        transformed = model[:-1].transform(row)
        explainer = shap.TreeExplainer(classifier)
        values = explainer.shap_values(transformed)
        if isinstance(values, list):
            values = values[-1]
        values = np.asarray(values)
        if values.ndim == 2:
            values = values[0]
        transformed_names = list(model.named_steps["feature_engineering"].get_feature_names_out(row.columns))
        contributions = sorted(
            [{"feature": name, "shap_value": float(value)}
             for name, value in zip(transformed_names, values)],
            key=lambda item: abs(item["shap_value"]),
            reverse=True,
        )
        result["local_feature_contributions"] = contributions[:10]
        result["global_feature_importance"] = [
            {"feature": item["feature"], "importance": abs(item["shap_value"])}
            for item in contributions[:10]
        ]
        result["method"] = "SHAP TreeExplainer contributions; not a causal explanation"
    except Exception:
        result["global_feature_importance"] = global_importance(model, feature_names)[:10]
    return result
