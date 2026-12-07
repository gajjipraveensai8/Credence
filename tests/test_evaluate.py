from src.evaluate import classification_metrics


def test_classification_metrics_returns_confusion_counts():
    result = classification_metrics([0, 0, 1, 1], [0.1, 0.8, 0.4, 0.9], 0.5)
    assert result["true_negatives"] == 1
    assert result["false_positives"] == 1
    assert result["false_negatives"] == 1
    assert result["true_positives"] == 1
    assert 0 <= result["roc_auc"] <= 1
