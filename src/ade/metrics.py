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


def _cluster_indices(groups) -> list[np.ndarray]:
    """Group row positions by cluster (PMID); return the rows of each cluster."""
    _, inverse = np.unique(np.asarray(groups), return_inverse=True)
    return [np.flatnonzero(inverse == k) for k in range(inverse.max() + 1)]


def bootstrap_ci(
    y_true, y_pred, groups, reps: int = 1000, seed: int = 0, alpha: float = 0.05
) -> dict[str, list[float]]:
    """Resample whole clusters with replacement; return a 95% CI for each metric."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    clusters = _cluster_indices(groups)
    rng = np.random.default_rng(seed)

    keys = ("precision", "recall", "f1", "specificity")
    draws = {k: [] for k in keys}
    for _ in range(reps):
        picked = rng.integers(0, len(clusters), size=len(clusters))
        idx = np.concatenate([clusters[i] for i in picked])
        m = classification_metrics(y_true[idx], y_pred[idx])
        for k in keys:
            draws[k].append(m[k])

    lo, hi = 100 * alpha / 2, 100 * (1 - alpha / 2)
    return {k: [float(np.percentile(v, lo)), float(np.percentile(v, hi))] for k, v in draws.items()}


def paired_bootstrap(
    y_true,
    pred_a,
    pred_b,
    groups,
    metric: str = "f1",
    reps: int = 1000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict:
    """Compare A and B on the SAME resampled clusters; record the difference A - B."""
    y_true = np.asarray(y_true).astype(int)
    pred_a = np.asarray(pred_a).astype(int)
    pred_b = np.asarray(pred_b).astype(int)
    clusters = _cluster_indices(groups)
    rng = np.random.default_rng(seed)

    diffs = []
    for _ in range(reps):
        picked = rng.integers(0, len(clusters), size=len(clusters))
        idx = np.concatenate([clusters[i] for i in picked])
        a = classification_metrics(y_true[idx], pred_a[idx])[metric]
        b = classification_metrics(y_true[idx], pred_b[idx])[metric]
        diffs.append(a - b)
    diffs = np.array(diffs)

    observed = (
        classification_metrics(y_true, pred_a)[metric]
        - classification_metrics(y_true, pred_b)[metric]
    )
    lo, hi = 100 * alpha / 2, 100 * (1 - alpha / 2)
    return {
        "metric": metric,
        "diff": float(observed),
        "ci": [float(np.percentile(diffs, lo)), float(np.percentile(diffs, hi))],
        "share_a_better": float((diffs > 0).mean()),
    }


def best_f1_threshold(y_true, prob) -> float:
    """Find the threshold with the highest F1 on the given data. Use it on val only."""
    y_true = np.asarray(y_true).astype(int)
    prob = np.asarray(prob)
    best_t, best_f1 = 0.5, -1.0
    for t in np.unique(np.round(prob, 3)):
        f1 = classification_metrics(y_true, (prob >= t).astype(int))["f1"]
        if f1 > best_f1:
            best_t, best_f1 = float(t), f1
    return best_t


def threshold_for_recall(y_true, prob, target: float) -> float:
    """Find the highest threshold whose recall reaches target on the given data. Val only."""
    y_true = np.asarray(y_true).astype(int)
    prob = np.asarray(prob)
    for t in sorted(np.unique(np.round(prob, 3)), reverse=True):
        if classification_metrics(y_true, (prob >= t).astype(int))["recall"] >= target:
            return float(t)
    return 0.0
