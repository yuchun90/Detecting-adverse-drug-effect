from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from ade.pair import run_threshold

EPS = 1e-6


def logit(p) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def sigmoid(z) -> np.ndarray:
    return 1 / (1 + np.exp(-np.asarray(z, dtype=float)))


def fit_temperature(y_true, prob) -> float:
    """Find temperature T on val: divide the logit by T so that log loss is smallest."""
    z = logit(prob).reshape(-1, 1)
    y = np.asarray(y_true).astype(int)
    lr = LogisticRegression(C=np.inf, fit_intercept=False).fit(z, y)
    w = float(lr.coef_[0, 0])
    if w <= 0:
        raise ValueError("the model's scores are not positively related to the labels")
    return 1.0 / w


def apply_temperature(prob, temperature: float) -> np.ndarray:
    return sigmoid(logit(prob) / temperature)


def brier(y_true, prob) -> float:
    return float(np.mean((np.asarray(prob, float) - np.asarray(y_true, float)) ** 2))


def log_loss(y_true, prob) -> float:
    y = np.asarray(y_true, float)
    p = np.clip(np.asarray(prob, float), EPS, 1 - EPS)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def reliability(y_true, prob, bins: int = 10) -> list[dict]:
    """Split probabilities into equal-width bins; compare 'how much it said' with 'how many
    were actually positive'."""
    y = np.asarray(y_true, float)
    p = np.asarray(prob, float)
    idx = np.minimum((p * bins).astype(int), bins - 1)  # p = 1.0 goes into the last bin
    rows = []
    for b in range(bins):
        mask = idx == b
        if mask.any():
            rows.append(
                {
                    "bin": f"{b / bins:.1f}-{(b + 1) / bins:.1f}",
                    "n": int(mask.sum()),
                    "mean_prob": float(p[mask].mean()),
                    "frac_pos": float(y[mask].mean()),
                }
            )
    return rows


def ece(y_true, prob, bins: int = 10) -> float:
    rows = reliability(y_true, prob, bins)
    n = sum(r["n"] for r in rows)
    return float(sum(r["n"] / n * abs(r["mean_prob"] - r["frac_pos"]) for r in rows))


def summarize(y_true, prob, bins: int = 10) -> dict:
    return {
        "ece": ece(y_true, prob, bins),
        "brier": brier(y_true, prob),
        "log_loss": log_loss(y_true, prob),
        "reliability": reliability(y_true, prob, bins),
    }


def calibrate(run_dir: Path, bins: int = 10) -> dict:
    """Learn the temperature on val, compare before/after on test. Never modifies the run."""
    run_dir = Path(run_dir)
    val = pd.read_parquet(run_dir / "predictions_val.parquet")
    test = pd.read_parquet(run_dir / "predictions_test.parquet")
    if set(np.unique(val.prob)) <= {0.0, 1.0}:
        raise ValueError(f"{run_dir.name} only gives 0/1 answers; there is nothing to calibrate")

    t = fit_temperature(val.label, val.prob)
    key, thr = run_threshold(run_dir)
    return {
        "run": run_dir.name,
        "temperature": t,
        "threshold": {"key": key, "raw": thr, "calibrated": float(apply_temperature(thr, t))},
        "test_before": summarize(test.label, test.prob, bins),
        "test_after": summarize(test.label, apply_temperature(test.prob, t), bins),
    }


def _reliability_table(rows: list[dict]) -> list[str]:
    lines = ["| bin | n | mean prob | frac positive |", "|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['bin']} | {r['n']} | {r['mean_prob']:.3f} | {r['frac_pos']:.3f} |")
    return lines


def format_calibration(r: dict) -> str:
    b, a, th = r["test_before"], r["test_after"], r["threshold"]
    lines = [
        f"run = {r['run']}",
        f"temperature T = {r['temperature']:.3f} (fitted on val)",
        f"threshold ({th['key']}): {th['raw']:.3f} -> calibrated {th['calibrated']:.3f} "
        "(identical decisions)",
        "",
        "## Calibration metrics on test (lower is better)",
        "",
        "| metric | before | after |",
        "|---|---|---|",
    ]
    for k in ("ece", "brier", "log_loss"):
        lines.append(f"| {k} | {b[k]:.4f} | {a[k]:.4f} |")
    lines += ["", "## Reliability table: before", "", *_reliability_table(b["reliability"])]
    lines += ["", "## Reliability table: after", "", *_reliability_table(a["reliability"])]
    return "\n".join(lines)
