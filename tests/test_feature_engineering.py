import pandas as pd

from src.feature_engineering import CreditFeatureEngineer


def test_feature_engineering_adds_repayment_summaries_without_mutating_input():
    row = pd.DataFrame({
        **{f"bill_amt{i}": [100.0] for i in range(1, 7)},
        **{f"pay_amt{i}": [50.0] for i in range(1, 7)},
        **{name: [1.0] for name in ("pay_0", "pay_2", "pay_3", "pay_4", "pay_5", "pay_6")},
    })
    transformed = CreditFeatureEngineer().fit_transform(row)
    assert "payment_to_bill_ratio" in transformed
    assert transformed.loc[0, "payment_to_bill_ratio"] == 0.5
    assert transformed.loc[0, "delayed_month_count"] == 6
    assert "payment_to_bill_ratio" not in row.columns
