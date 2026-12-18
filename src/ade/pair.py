"""Paired comparison of two runs: same test set, same resampled clusters."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ade.metrics import classification_metrics, paired_bootstrap, threshold_for_recall

METRICS = ("precision", "recall", "f1")


def run_threshold(run_dir: Path) -> tuple[str, float]:
    """Same rule as compare: use val_tuned if present, otherwise fixed."""
    t = json.loads((run_dir / "metrics.json").read_text())["thresholds"]
    key = "val_tuned" if "val_tuned" in t else "fixed"
    return key, float(t[key])


def load_aligned(run_a: Path, run_b: Path, split: str) -> pd.DataFrame:
    """Align the two runs' predictions by id; fail if sentences or gold labels differ."""
    a = pd.read_parquet(run_a / f"predictions_{split}.parquet")
    b = pd.read_parquet(run_b / f"predictions_{split}.parquet")
    if set(a.id) != set(b.id):
        raise ValueError(f"{split}: the two runs were not evaluated on the same sentences")
    df = a[["id", "pmid", "label", "prob"]].merge(
        b[["id", "label", "prob"]], on="id", suffixes=("_a", "_b"), validate="one_to_one"
    )
    if not (df.label_a == df.label_b).all():
        raise ValueError(f"{split}: the two runs disagree on the gold labels")
    return df


def _compare(y, pred_a, pred_b, groups, reps: int, seed: int) -> dict:
    out = {}
    for m in METRICS:
        r = paired_bootstrap(y, pred_a, pred_b, groups, metric=m, reps=reps, seed=seed)
        out[m] = {
            "a": classification_metrics(y, pred_a)[m],
            "b": classification_metrics(y, pred_b)[m],
            **r,
        }
    return out


def pair(run_a: Path, run_b: Path, reps: int = 1000, seed: int = 42) -> dict:
    run_a, run_b = Path(run_a), Path(run_b)
    key_a, t_a = run_threshold(run_a)
    key_b, t_b = run_threshold(run_b)
    val = load_aligned(run_a, run_b, "val")
    test = load_aligned(run_a, run_b, "test")

    y, groups = test.label_a.to_numpy(), test.pmid.to_numpy()
    pred_a = (test.prob_a >= t_a).astype(int)
    pred_b = (test.prob_b >= t_b).astype(int)

    result = {
        "a": {"run": run_a.name, "threshold": t_a, "key": key_a},
        "b": {"run": run_b.name, "threshold": t_b, "key": key_b},
        "own": _compare(y, pred_a, pred_b, groups, reps, seed),
        "matched": None,
    }

    # A needs continuous probabilities to move its threshold; skip if it only gives 0/1 (an LLM)
    if not set(np.unique(val.prob_a)) <= {0.0, 1.0}:
        val_pred_b = (val.prob_b >= t_b).astype(int)
        target = classification_metrics(val.label_a, val_pred_b)["recall"]
        t_match = threshold_for_recall(val.label_a, val.prob_a, target)
        pred_match = (test.prob_a >= t_match).astype(int)
        result["matched"] = {
            "target_recall_val": target,
            "threshold": t_match,
            "metrics": _compare(y, pred_match, pred_b, groups, reps, seed),
        }
    return result


def _table(metrics: dict) -> list[str]:
    lines = [
        "| metric | A | B | A - B (95% CI) | share A better |",
        "|---|---|---|---|---|",
    ]
    for m, r in metrics.items():
        lo, hi = r["ci"]
        ci = f"{r['diff']:+.3f} ({lo:+.3f} to {hi:+.3f})"
        lines.append(f"| {m} | {r['a']:.3f} | {r['b']:.3f} | {ci} | {r['share_a_better']:.2f} |")
    return lines


def format_pair(r: dict) -> str:
    a, b = r["a"], r["b"]
    lines = [
        f"A = {a['run']} (threshold {a['threshold']:.3f}, {a['key']})",
        f"B = {b['run']} (threshold {b['threshold']:.3f}, {b['key']})",
        "",
        "## Each run at its own threshold (test)",
        "",
        *_table(r["own"]),
    ]
    if r["matched"]:
        mt = r["matched"]
        lines += [
            "",
            "## A matched to B's recall (test)",
            "",
            f"B's recall on val = {mt['target_recall_val']:.3f}; "
            f"threshold chosen for A on val = {mt['threshold']:.3f}",
            "",
            *_table(mt["metrics"]),
        ]
    return "\n".join(lines)
