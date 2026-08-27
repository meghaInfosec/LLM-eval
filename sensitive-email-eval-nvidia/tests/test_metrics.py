"""Unit tests for metrics.py -- run with: pytest"""

from src.metrics import build_confusion_matrix


def test_perfect_classifier():
    rows = [
        {"true_label": "Sensitive", "predicted_label": "Sensitive"},
        {"true_label": "Not Sensitive", "predicted_label": "Not Sensitive"},
    ]
    cm = build_confusion_matrix(rows)
    assert cm.accuracy == 100.0
    assert cm.precision == 100.0
    assert cm.recall == 100.0
    assert cm.f1 == 100.0


def test_false_negative_hurts_recall_not_precision():
    rows = [
        {"true_label": "Sensitive", "predicted_label": "Sensitive"},
        {"true_label": "Sensitive", "predicted_label": "Not Sensitive"},  # missed
        {"true_label": "Not Sensitive", "predicted_label": "Not Sensitive"},
    ]
    cm = build_confusion_matrix(rows)
    assert cm.precision == 100.0
    assert round(cm.recall) == 50
    assert round(cm.accuracy) == 67


def test_false_positive_hurts_precision_not_recall():
    rows = [
        {"true_label": "Not Sensitive", "predicted_label": "Sensitive"},  # false alarm
        {"true_label": "Sensitive", "predicted_label": "Sensitive"},
    ]
    cm = build_confusion_matrix(rows)
    assert cm.recall == 100.0
    assert round(cm.precision) == 50


def test_empty_dataset_does_not_crash():
    cm = build_confusion_matrix([])
    assert cm.accuracy == 0.0
    assert cm.precision == 0.0
    assert cm.recall == 0.0
