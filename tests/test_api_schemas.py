import pytest
from pydantic import ValidationError

from app.schemas import CreditApplication
from src.preprocessing import MODEL_BASE_FEATURES


def valid_payload():
    return {name: 0 for name in MODEL_BASE_FEATURES}


def test_credit_application_requires_all_model_features():
    payload = valid_payload()
    del payload["pay_amt6"]
    with pytest.raises(ValidationError):
        CreditApplication(**payload)


def test_credit_application_rejects_demographic_columns():
    payload = valid_payload()
    payload["age"] = 35
    with pytest.raises(ValidationError):
        CreditApplication(**payload)
