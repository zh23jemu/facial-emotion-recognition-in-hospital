from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score


@dataclass
class EvaluationResult:
    accuracy: float
    macro_precision: float
    macro_recall: float
    macro_f1: float
    confusion_matrix: np.ndarray
    report: dict[str, object]


def compute_metrics(y_true: list[int], y_pred: list[int], class_names: list[str]) -> EvaluationResult:
    labels = list(range(len(class_names)))
    return EvaluationResult(
        accuracy=float(accuracy_score(y_true, y_pred)),
        macro_precision=float(precision_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        macro_recall=float(recall_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        macro_f1=float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        confusion_matrix=confusion_matrix(y_true, y_pred, labels=labels),
        report=classification_report(
            y_true,
            y_pred,
            labels=labels,
            target_names=class_names,
            output_dict=True,
            zero_division=0,
        ),
    )
