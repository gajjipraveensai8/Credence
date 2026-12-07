"""Model artifact loading and prediction orchestration."""
from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

import joblib

from app.schemas import CreditApplication
from src.explainability import explain_prediction
from src.feature_engineering import CreditFeatureEngineer
from src.preprocessing import MODEL_BASE_FEATURES


def _model_path() -> Path:
    return Path(os.getenv("CREDENCE_MODEL_PATH", "models/credit_risk_pipeline.joblib"))


@lru_cache(maxsize=1)
def load_model():
    path = _model_path()
    if not path.exists():
        raise FileNotFoundError(f"Model artifact not found at {path}. Run `python scripts/train.py`.")
    return joblib.load(path)


def _read_json(name: str) -> dict:
    path = Path("reports") / name
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def get_model_info() -> dict:
    return _read_json("model_info.json")


def get_metrics() -> dict:
    return _read_json("metrics.json")


def predict(application: CreditApplication) -> dict:
    model = load_model()
    info = get_model_info()
    threshold = float(info.get("decision_threshold", os.getenv("CREDENCE_THRESHOLD", 0.5)))
    probability = float(model.predict_proba(application.as_model_row())[:, 1][0])
    return {
        "default_probability": probability,
        "predicted_default": probability >= threshold,
        "risk_band": "high" if probability >= 0.5 else "medium" if probability >= 0.25 else "low",
        "decision_threshold": threshold,
        "model_version": info.get("model_version"),
    }


def explain(application: CreditApplication) -> dict:
    model = load_model()
    feature_names = CreditFeatureEngineer().get_feature_names_out(MODEL_BASE_FEATURES)
    result = explain_prediction(model, application.as_model_row(), feature_names)
    info = get_model_info()
    threshold = float(info.get("decision_threshold", 0.5))
    result["decision_threshold"] = threshold
    result["predicted_default"] = result["default_probability"] >= threshold
    result["model_version"] = info.get("model_version")
    return result
