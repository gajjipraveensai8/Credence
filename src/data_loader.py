"""Download and normalize the UCI credit-card default dataset."""
from __future__ import annotations

from pathlib import Path
from urllib.request import urlretrieve

import pandas as pd

UCI_DATASET_ID = 350
UCI_EXCEL_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00350/"
    "default%20of%20credit%20card%20clients.xls"
)


def _normalize_columns(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame.columns = [
        str(column).strip().lower().replace(" ", "_").replace(".", "_")
        for column in frame.columns
    ]
    positional_features = [f"x{index}" for index in range(1, 24)]
    if set(positional_features).issubset(frame.columns):
        source_names = [
            "limit_bal", "sex", "education", "marriage", "age", "pay_0", "pay_2",
            "pay_3", "pay_4", "pay_5", "pay_6", "bill_amt1", "bill_amt2",
            "bill_amt3", "bill_amt4", "bill_amt5", "bill_amt6", "pay_amt1",
            "pay_amt2", "pay_amt3", "pay_amt4", "pay_amt5", "pay_amt6",
        ]
        frame = frame.rename(columns={f"x{index}": name for index, name in enumerate(source_names, 1)})
    aliases = {
        "default_payment_next_month": "default",
        "default_payment_next_month_": "default",
        "y": "default",
        "pay_0": "pay_0",
    }
    return frame.rename(columns={key: value for key, value in aliases.items() if key in frame})


def load_uci_dataset(cache_path: str | Path = "data/raw/default_of_credit_card_clients.csv") -> pd.DataFrame:
    """Fetch dataset 350 via ucimlrepo; use the official Excel URL if import is unavailable."""
    cache_path = Path(cache_path)
    if cache_path.exists():
        return _normalize_columns(pd.read_csv(cache_path))
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        from ucimlrepo import fetch_ucirepo
    except ImportError:
        excel_path = cache_path.with_suffix(".xls")
        urlretrieve(UCI_EXCEL_URL, excel_path)
        frame = pd.read_excel(excel_path, header=1)
        frame = _normalize_columns(frame)
        frame.to_csv(cache_path, index=False)
        return frame

    dataset = fetch_ucirepo(id=UCI_DATASET_ID)
    features = dataset.data.features.copy()
    target = dataset.data.targets.copy()
    frame = pd.concat([features.reset_index(drop=True), target.reset_index(drop=True)], axis=1)
    frame = _normalize_columns(frame)
    frame.to_csv(cache_path, index=False)
    return frame
