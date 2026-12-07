"""Leakage-conscious feature transformations fitted within sklearn pipelines."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class CreditFeatureEngineer(BaseEstimator, TransformerMixin):
    """Add repayment and utilization summaries from the six monthly observations."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        frame = pd.DataFrame(X).copy()
        frame.columns = list(X.columns) if isinstance(X, pd.DataFrame) else [f"x{i}" for i in range(frame.shape[1])]
        bill_cols = [f"bill_amt{i}" for i in range(1, 7) if f"bill_amt{i}" in frame]
        pay_cols = [f"pay_amt{i}" for i in range(1, 7) if f"pay_amt{i}" in frame]
        delay_cols = [name for name in ("pay_0", "pay_2", "pay_3", "pay_4", "pay_5", "pay_6") if name in frame]
        if bill_cols and pay_cols:
            frame["mean_bill_amount"] = frame[bill_cols].mean(axis=1)
            frame["mean_payment_amount"] = frame[pay_cols].mean(axis=1)
            frame["payment_to_bill_ratio"] = (
                frame["mean_payment_amount"] / frame["mean_bill_amount"].abs().replace(0, np.nan)
            ).replace([np.inf, -np.inf], np.nan).fillna(0)
            frame["total_bill_amount"] = frame[bill_cols].sum(axis=1)
            frame["total_payment_amount"] = frame[pay_cols].sum(axis=1)
            frame["payment_amount_variability"] = frame[pay_cols].std(axis=1).fillna(0)
            frame["bill_amount_growth_rate"] = (
                (frame["bill_amt6"] - frame["bill_amt1"]) /
                frame["bill_amt1"].abs().replace(0, np.nan)
            ).replace([np.inf, -np.inf], np.nan).fillna(0)
        if "bill_amt1" in frame and "limit_bal" in frame:
            frame["credit_utilization_ratio"] = (
                frame["bill_amt1"] / frame["limit_bal"].abs().replace(0, np.nan)
            ).replace([np.inf, -np.inf], np.nan).fillna(0)
            frame["outstanding_balance_indicator"] = (frame[bill_cols].mean(axis=1) > 0).astype(int)
        if delay_cols:
            frame["max_payment_delay"] = frame[delay_cols].max(axis=1)
            frame["mean_payment_delay"] = frame[delay_cols].mean(axis=1)
            frame["delayed_month_count"] = (frame[delay_cols] > 0).sum(axis=1)
            frame["recent_repayment_delay"] = frame["pay_0"]
            frame["repayment_consistency"] = frame[delay_cols].std(axis=1).fillna(0)
        return frame

    def get_feature_names_out(self, input_features=None):
        names = list(input_features) if input_features is not None else []
        additions = ["mean_bill_amount", "mean_payment_amount", "payment_to_bill_ratio",
                     "total_bill_amount", "total_payment_amount", "max_payment_delay",
                     "mean_payment_delay", "delayed_month_count", "payment_amount_variability",
                     "bill_amount_growth_rate", "credit_utilization_ratio",
                     "outstanding_balance_indicator", "recent_repayment_delay",
                     "repayment_consistency"]
        return np.asarray(names + [name for name in additions if name not in names], dtype=object)
