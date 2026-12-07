import pandas as pd
import pytest

from src.preprocessing import BASE_FEATURES, TARGET, clean_dataset, split_dataset


def sample_frame(n=100):
    frame = pd.DataFrame({name: range(n) for name in BASE_FEATURES})
    frame[TARGET] = [index % 2 for index in range(n)]
    return frame


def test_clean_dataset_normalizes_target_alias_and_selects_expected_columns():
    frame = sample_frame().rename(columns={"default": "default payment next month"})
    cleaned = clean_dataset(frame)
    assert cleaned.columns.tolist() == BASE_FEATURES + [TARGET]
    assert cleaned[TARGET].isin([0, 1]).all()


def test_split_dataset_is_stratified_and_70_15_15():
    train, validation, test = split_dataset(sample_frame())
    assert (len(train), len(validation), len(test)) == (70, 15, 15)
    assert abs(train[TARGET].mean() - 0.5) <= 0.02
    assert abs(validation[TARGET].mean() - 0.5) <= 0.04


def test_clean_dataset_rejects_missing_required_feature():
    with pytest.raises(ValueError, match="missing required columns"):
        clean_dataset(sample_frame().drop(columns="pay_amt6"))
