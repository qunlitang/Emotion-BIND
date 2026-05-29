"""Classification metrics used by the training and evaluation scripts."""

from __future__ import annotations

from typing import Dict, List

import numpy as np


def compute_metrics(y_true: List[int], y_pred: List[int], labels: List[str]) -> Dict[str, object]:
    num_classes = len(labels)
    confusion = np.zeros((num_classes, num_classes), dtype=np.int64)
    for target, prediction in zip(y_true, y_pred):
        confusion[int(target), int(prediction)] += 1

    support = confusion.sum(axis=1)
    predicted = confusion.sum(axis=0)
    correct = np.diag(confusion)

    recall = np.divide(correct, support, out=np.zeros_like(correct, dtype=float), where=support > 0)
    precision = np.divide(
        correct, predicted, out=np.zeros_like(correct, dtype=float), where=predicted > 0
    )
    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros_like(recall, dtype=float),
        where=(precision + recall) > 0,
    )

    total = max(int(support.sum()), 1)
    accuracy = float(correct.sum() / total)
    uar = float(recall[support > 0].mean()) if np.any(support > 0) else 0.0
    war = float((recall * support).sum() / total)
    weighted_f1 = float((f1 * support).sum() / total)

    per_class = {
        label: {
            "support": int(support[index]),
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1": float(f1[index]),
        }
        for index, label in enumerate(labels)
    }
    return {
        "accuracy": accuracy,
        "uar": uar,
        "war": war,
        "weighted_f1": weighted_f1,
        "per_class": per_class,
        "confusion_matrix": confusion.tolist(),
    }

