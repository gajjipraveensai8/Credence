"""Credence credit-risk scoring API."""
from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[1] / ".env")
from app.schemas import BatchPredictionRequest, BatchPredictionResponse, CreditApplication, PredictionResponse
from app.services import prediction_service
from database.init_db import log_prediction, monitoring_snapshot

app = FastAPI(
    title="Credence Credit Risk API",
    description="Credit default risk scoring using the UCI Default of Credit Card Clients dataset.",
    version="1.0.0",
)


def _score(application: CreditApplication) -> dict:
    try:
        result = prediction_service.predict(application)
        log_prediction(result["default_probability"], result["predicted_default"],
                       result.get("model_version"), application.model_dump())
        return result
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/health")
def health():
    try:
        prediction_service.load_model()
        model_loaded = True
    except Exception:
        model_loaded = False
    return {"status": "ok", "model_loaded": model_loaded}


@app.get("/model-info")
def model_info():
    info = prediction_service.get_model_info()
    if not info:
        raise HTTPException(status_code=404, detail="Model information not found. Train a model first.")
    return info


@app.get("/metrics")
def metrics():
    result = prediction_service.get_metrics()
    if not result:
        raise HTTPException(status_code=404, detail="Metrics not found. Train a model first.")
    return result


@app.post("/predict", response_model=PredictionResponse)
def predict(application: CreditApplication):
    return _score(application)


@app.post("/predict-batch", response_model=BatchPredictionResponse)
def predict_batch(request: BatchPredictionRequest):
    return {"predictions": [_score(application) for application in request.applications]}


@app.post("/explain")
def explain(application: CreditApplication):
    try:
        return prediction_service.explain(application)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/monitoring")
def monitoring():
    return monitoring_snapshot()
