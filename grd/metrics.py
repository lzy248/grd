from __future__ import annotations

from typing import Sequence

from sklearn.metrics import accuracy_score, f1_score, recall_score


def binary_metrics(
    labels: Sequence[int], scores: Sequence[float], threshold: float = 0.5
) -> dict[str, float | int]:
    predictions = [int(score >= threshold) for score in scores]
    return {
        "count": len(labels),
        "threshold": threshold,
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_f1": float(
            f1_score(labels, predictions, average="macro", zero_division=0)
        ),
        "support_f1": float(
            f1_score(labels, predictions, pos_label=1, zero_division=0)
        ),
        "support_recall": float(
            recall_score(labels, predictions, pos_label=1, zero_division=0)
        ),
        "non_support_recall": float(
            recall_score(labels, predictions, pos_label=0, zero_division=0)
        ),
        "false_support_rate": float(
            sum(gold == 0 and pred == 1 for gold, pred in zip(labels, predictions))
            / max(1, sum(gold == 0 for gold in labels))
        ),
    }
