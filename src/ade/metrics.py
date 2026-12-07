"""Classification metrics, all derived from the four cells of the confusion matrix."""

import numpy as np


def confusion(y_true, y_pred) -> dict[str, int]:
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    return {
        "tp": int(((y_pred == 1) & (y_true == 1)).sum()),
        "fp": int(((y_pred == 1) & (y_true == 0)).sum()),
        "fn": int(((y_pred == 0) & (y_true == 1)).sum()),
        "tn": int(((y_pred == 0) & (y_true == 0)).sum()),
    }


def _div(a: float, b: float) -> float:
    """Return 0 when the denominator is 0, instead of raising or producing NaN."""
    return float(a / b) if b else 0.0


def classification_metrics(y_true, y_pred) -> dict:
    c = confusion(y_true, y_pred)
    tp, fp, fn, tn = c["tp"], c["fp"], c["fn"], c["tn"]
    precision = _div(tp, tp + fp)
    recall = _div(tp, tp + fn)
    return {
        **c,
        "n": tp + fp + fn + tn,
        "precision": precision,
        "recall": recall,
        "f1": _div(2 * precision * recall, precision + recall),
        "specificity": _div(tn, tn + fp),
        "accuracy": _div(tp + tn, tp + fp + fn + tn),
    }
