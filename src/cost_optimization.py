"""Decision-threshold selection based on an explicitly stated cost matrix."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score, recall_score


def threshold_comparison(y_true, probabilities,
                         false_positive_cost: float = 1.0,
                         false_negative_cost: float = 5.0) -> dict:
    """Calculate standard and cost-sensitive threshold candidates on one held-out partition."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(probabilities, dtype=float)
    candidates = {
        "default_0_5": 0.5,
        "f1_optimized": float(max(
            np.unique(np.concatenate(([0.0, 1.0], p))),
            key=lambda threshold: f1_score(y, p >= threshold, zero_division=0),
        )),
        "recall_oriented": float(max(
            np.unique(np.concatenate(([0.0, 1.0], p))),
            key=lambda threshold: recall_score(y, p >= threshold, zero_division=0),
        )),
    }
    cost = optimize_threshold(
        y, p, false_positive_cost=false_positive_cost,
        false_negative_cost=false_negative_cost,
    )
    candidates["minimum_cost"] = cost["threshold"]
    comparison = []
    for name, threshold in candidates.items():
        pred = p >= threshold
        fp = int(np.sum((y == 0) & pred))
        fn = int(np.sum((y == 1) & ~pred))
        comparison.append({
            "strategy": name,
            "threshold": float(threshold),
            "false_positives": fp,
            "false_negatives": fn,
            "expected_cost_per_account":
                float((fp * false_positive_cost + fn * false_negative_cost) / max(len(y), 1)),
        })
    return {"thresholds": candidates, "comparison": comparison, "minimum_cost": cost}


def optimize_threshold(y_true, probabilities, false_positive_cost: float = 1.0,
                       false_negative_cost: float = 5.0) -> dict:
    """Choose the validation threshold with lowest expected per-account error cost."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(probabilities, dtype=float)
    candidates = np.unique(np.concatenate(([0.0, 1.0], p)))
    best = None
    for threshold in candidates:
        pred = p >= threshold
        fp = int(np.sum((y == 0) & pred))
        fn = int(np.sum((y == 1) & ~pred))
        cost = float((fp * false_positive_cost + fn * false_negative_cost) / max(len(y), 1))
        record = {"threshold": float(threshold), "expected_cost_per_account": cost,
                  "false_positive_cost": float(false_positive_cost),
                  "false_negative_cost": float(false_negative_cost),
                  "false_positives": fp, "false_negatives": fn}
        if best is None or record["expected_cost_per_account"] < best["expected_cost_per_account"]:
            best = record
    return best
