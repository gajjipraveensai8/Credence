# Data dictionary

## Dataset

UCI Machine Learning Repository, **Default of Credit Card Clients**, dataset ID 350. The response is whether a client defaulted on payment in the following month. Values originate from a Taiwan credit-card client dataset; units and category encodings follow the source. The raw dataset is fetched at runtime and is not included in this repository.

## Source predictors

| Field | Meaning |
|---|---|
| `limit_bal` | Credit limit (NT dollars) |
| `sex` | Source sex category; excluded from model features |
| `education` | Source education category; excluded from model features |
| `marriage` | Source marital-status category; excluded from model features |
| `age` | Age in years; excluded from model features |
| `pay_0`, `pay_2`–`pay_6` | Repayment status, September through April 2005; `pay_0` denotes September, with later names retaining source convention |
| `bill_amt1`–`bill_amt6` | Bill statement amounts, September through April |
| `pay_amt1`–`pay_amt6` | Previous payment amounts, September through April |
| `default` | Target: 1 = default next month, 0 = no default |

The source predictor count is 23, including four demographic variables. The production-style model interface deliberately accepts the other 19 predictors only.

## Engineered model inputs

Derived per application within the sklearn pipeline: mean and total bill amount, mean and total payment amount, payment-to-absolute-bill ratio (0 when the bill denominator is zero), maximum and mean repayment delay, and count of months with positive repayment delay. Feature engineering and imputation are fit as pipeline stages, not before data splitting.

The source has encoded categories and atypical values; this project preserves them as numeric inputs rather than asserting they are ordered natural quantities. Review source documentation and data quality before operational use.
