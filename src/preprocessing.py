"""Schema-aware cleaning and data splitting."""
from __future__ import annotations

from typing import Tuple

import pandas as pd
from sklearn.model_selection import train_test_split

TARGET = "default"
DEMOGRAPHIC_COLUMNS = ["sex", "education", "marriage", "age"]
BASE_FEATURES = [
    "limit_bal", "sex", "education", "marriage", "age",
    "pay_0", "pay_2", "pay_3", "pay_4", "pay_5", "pay_6",
    "bill_amt1", "bill_amt2", "bill_amt3", "bill_amt4", "bill_amt5", "bill_amt6",
    "pay_amt1", "pay_amt2", "pay_amt3", "pay_amt4", "pay_amt5", "pay_amt6",
]
MODEL_BASE_FEATURES = [column for column in BASE_FEATURES if column not in DEMOGRAPHIC_COLUMNS]


def clean_dataset(frame: pd.DataFrame) -> pd.DataFrame:
    """Normalize UCI aliases and reject malformed rows without silently imputing target."""
    data = frame.copy()
    data.columns = [str(column).strip().lower().replace(" ", "_").replace(".", "_") for column in data]
    positional_features = [f"x{index}" for index in range(1, 24)]
    if set(positional_features).issubset(data.columns):
        source_names = [
            "limit_bal", "sex", "education", "marriage", "age", "pay_0", "pay_2",
            "pay_3", "pay_4", "pay_5", "pay_6", "bill_amt1", "bill_amt2",
            "bill_amt3", "bill_amt4", "bill_amt5", "bill_amt6", "pay_amt1",
            "pay_amt2", "pay_amt3", "pay_amt4", "pay_amt5", "pay_amt6",
        ]
        data = data.rename(columns={f"x{index}": name for index, name in enumerate(source_names, 1)})
    target_candidates = ("default", "default_payment_next_month", "y")
    if TARGET not in data:
        source = next((name for name in target_candidates if name in data), None)
        if source is None:
            raise ValueError(f"Dataset is missing target column; expected one of {target_candidates}.")
        data = data.rename(columns={source: TARGET})
    missing = sorted(set(BASE_FEATURES + [TARGET]) - set(data.columns))
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    data = data.loc[:, BASE_FEATURES + [TARGET]].copy()
    for column in data:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    data = data.dropna(subset=[TARGET])
    data[TARGET] = data[TARGET].astype(int)
    data = data[data[TARGET].isin([0, 1])]
    return data.reset_index(drop=True)


def split_dataset(
    data: pd.DataFrame, test_size: float = 0.15, validation_size: float = 0.15, random_state: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create stratified 70/15/15 train, validation, and holdout test partitions."""
    if not 0 < test_size < 1 or not 0 < validation_size < 1 or test_size + validation_size >= 1:
        raise ValueError("test_size and validation_size must be positive and sum to less than one.")
    test_count = int(round(len(data) * test_size))
    validation_count = int(round(len(data) * validation_size))
    train_val, test = train_test_split(
        data, test_size=test_count, stratify=data[TARGET], random_state=random_state
    )
    train, validation = train_test_split(
        train_val, test_size=validation_count, stratify=train_val[TARGET], random_state=random_state
    )
    return train.reset_index(drop=True), validation.reset_index(drop=True), test.reset_index(drop=True)
