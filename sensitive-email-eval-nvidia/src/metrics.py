"""
metrics.py
==========
Pure functions for computing eval metrics from prediction results.
Kept separate from eval.py so they are independently unit-testable.
"""

from __future__ import annotations
from dataclasses import dataclass


@dataclass
class ConfusionMatrix:
    tp: int
    fp: int
    tn: int
    fn: int

    @property
    def total(self) -> int:
        return self.tp + self.fp + self.tn + self.fn

    @property
    def accuracy(self) -> float:
        return (self.tp + self.tn) / self.total * 100 if self.total else 0.0

    @property
    def precision(self) -> float:
        denom = self.tp + self.fp
        return (self.tp / denom * 100) if denom else 0.0

    @property
    def recall(self) -> float:
        denom = self.tp + self.fn
        return (self.tp / denom * 100) if denom else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return (2 * p * r / (p + r)) if (p + r) else 0.0


def build_confusion_matrix(rows: list[dict], positive_label: str = "Sensitive") -> ConfusionMatrix:
    tp = fp = tn = fn = 0
    for row in rows:
        true, pred = row["true_label"], row["predicted_label"]
        if true == positive_label and pred == positive_label:
            tp += 1
        elif true != positive_label and pred == positive_label:
            fp += 1
        elif true != positive_label and pred != positive_label:
            tn += 1
        else:
            fn += 1
    return ConfusionMatrix(tp=tp, fp=fp, tn=tn, fn=fn)
