"""Dataset-level descriptive summaries; no model-derived values are fabricated."""
from __future__ import annotations

import pandas as pd

from src.preprocessing import DEMOGRAPHIC_COLUMNS, TARGET


def summarize_dataset(data: pd.DataFrame) -> dict:
    counts = data[TARGET].value_counts().sort_index()
    return {
        "rows": int(len(data)),
        "columns": int(data.shape[1]),
        "target_counts": {str(int(k)): int(v) for k, v in counts.items()},
        "default_rate": float(data[TARGET].mean()),
        "missing_values": {str(k): int(v) for k, v in data.isna().sum().items() if v},
        "demographic_columns": [name for name in DEMOGRAPHIC_COLUMNS if name in data],
        "numeric_summary": data.describe().to_dict(),
    }
