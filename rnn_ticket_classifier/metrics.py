"""Dependency-free multiclass metrics."""

from __future__ import annotations

from typing import Any

import torch


def confusion_matrix(
    targets: list[int], predictions: list[int], number_of_classes: int
) -> torch.Tensor:
    matrix = torch.zeros((number_of_classes, number_of_classes), dtype=torch.long)
    for target, prediction in zip(targets, predictions, strict=True):
        matrix[target, prediction] += 1
    return matrix


def classification_report(
    targets: list[int], predictions: list[int], id_to_label: dict[int, str]
) -> dict[str, Any]:
    matrix = confusion_matrix(targets, predictions, len(id_to_label))
    per_class: dict[str, dict[str, float | int]] = {}
    f1_values: list[float] = []

    for class_id in range(len(id_to_label)):
        true_positive = matrix[class_id, class_id].item()
        false_positive = matrix[:, class_id].sum().item() - true_positive
        false_negative = matrix[class_id, :].sum().item() - true_positive
        support = matrix[class_id, :].sum().item()
        precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
        recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        f1_values.append(f1)
        per_class[id_to_label[class_id]] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "support": support,
        }

    accuracy = (
        matrix.diag().sum().item() / matrix.sum().item() if matrix.sum().item() else 0.0
    )
    return {
        "accuracy": round(accuracy, 4),
        "macro_f1": round(sum(f1_values) / len(f1_values), 4),
        "per_class": per_class,
        "confusion_matrix": matrix.tolist(),
    }
