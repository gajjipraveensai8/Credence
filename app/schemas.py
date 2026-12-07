"""Validated API request and response schemas."""
from pydantic import BaseModel, ConfigDict, Field

from src.preprocessing import MODEL_BASE_FEATURES


class CreditApplication(BaseModel):
    model_config = ConfigDict(extra="forbid")

    limit_bal: float = Field(ge=0)
    pay_0: float
    pay_2: float
    pay_3: float
    pay_4: float
    pay_5: float
    pay_6: float
    bill_amt1: float
    bill_amt2: float
    bill_amt3: float
    bill_amt4: float
    bill_amt5: float
    bill_amt6: float
    pay_amt1: float
    pay_amt2: float
    pay_amt3: float
    pay_amt4: float
    pay_amt5: float
    pay_amt6: float

    def as_model_row(self):
        import pandas as pd
        return pd.DataFrame([{name: getattr(self, name) for name in MODEL_BASE_FEATURES}])


class BatchPredictionRequest(BaseModel):
    applications: list[CreditApplication] = Field(min_length=1, max_length=500)


class PredictionResponse(BaseModel):
    default_probability: float
    predicted_default: bool
    risk_band: str
    decision_threshold: float
    model_version: str | None = None


class BatchPredictionResponse(BaseModel):
    predictions: list[PredictionResponse]
