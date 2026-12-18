"""Deployment bundle: the model, temperature, threshold and triage bounds in one folder."""

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from ade.calibration import apply_temperature
from ade.provenance import git_commit

ZONES = ("NOT_ADR", "REVIEW", "ADR")


def triage_bounds(
    y_true, prob, max_pos_rate_low: float = 0.02, min_precision_high: float = 0.90
) -> tuple[float, float]:
    """Choose the triage bounds on the given data. Use it on val only."""
    y = np.asarray(y_true).astype(int)
    p = np.asarray(prob, dtype=float)
    cands = np.unique(np.round(p, 3))

    # low: go upward; stop as soon as the ADR rate among sentences below t exceeds the limit
    low = 0.0
    for t in cands:
        below = p < t
        if below.any() and y[below].mean() > max_pos_rate_low:
            break
        low = float(t)

    # high: go upward; the first t whose sentences at or above it reach the target precision
    high = 1.0
    for t in cands:
        above = p >= t
        if above.any() and y[above].mean() >= min_precision_high:
            high = float(t)
            break

    if low > high:
        raise ValueError(f"no review zone (low={low:.3f} > high={high:.3f}); adjust the targets")
    return low, high


def zone_summary(y_true, prob, low: float, high: float) -> dict:
    """How many sentences fall in each zone, and what share of them are actually ADR."""
    y = np.asarray(y_true).astype(int)
    p = np.asarray(prob, dtype=float)
    masks = {"NOT_ADR": p < low, "REVIEW": (p >= low) & (p < high), "ADR": p >= high}
    return {
        z: {
            "n": int(m.sum()),
            "share": float(m.mean()),
            "ade_rate": float(y[m].mean()) if m.any() else None,
        }
        for z, m in masks.items()
    }


def build_bundle(
    run_dir: Path,
    calibration_file: Path,
    out_dir: Path,
    max_pos_rate_low: float = 0.02,
    min_precision_high: float = 0.90,
) -> dict:
    run_dir, out_dir = Path(run_dir), Path(out_dir)
    cal = json.loads(Path(calibration_file).read_text())
    if cal["run"] != run_dir.name:
        raise ValueError(f"calibration is for {cal['run']}, not {run_dir.name}")
    if not (run_dir / "model").is_dir():
        raise ValueError(f"{run_dir.name} has no saved model directory")
    if out_dir.exists():
        raise FileExistsError(f"{out_dir} already exists; bundles are never overwritten")

    t = cal["temperature"]
    val = pd.read_parquet(run_dir / "predictions_val.parquet")
    test = pd.read_parquet(run_dir / "predictions_test.parquet")
    p_val = apply_temperature(val.prob, t)
    p_test = apply_temperature(test.prob, t)

    low, high = triage_bounds(val.label, p_val, max_pos_rate_low, min_precision_high)
    run_cfg = yaml.safe_load((run_dir / "config.yaml").read_text())

    meta = {
        "run": run_dir.name,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit(),
        "model_dir": "model",
        "max_length": run_cfg["encoder"]["max_length"],
        "temperature": t,
        "threshold": cal["threshold"]["calibrated"],
        "triage": {
            "low": low,
            "high": high,
            "max_pos_rate_low": max_pos_rate_low,
            "min_precision_high": min_precision_high,
        },
        "val_zones": zone_summary(val.label, p_val, low, high),
        "test_zones": zone_summary(test.label, p_test, low, high),
    }

    shutil.copytree(run_dir / "model", out_dir / "model")
    (out_dir / "bundle.json").write_text(json.dumps(meta, indent=2))
    return meta


def _rate(z: dict) -> str:
    return "-" if z["ade_rate"] is None else f"{z['ade_rate']:.1%}"


def format_bundle(m: dict) -> str:
    tr = m["triage"]
    lines = [
        f"bundle <- {m['run']}",
        f"T = {m['temperature']:.3f}, main threshold (calibrated) = {m['threshold']:.3f}",
        f"triage bounds (chosen on val): low = {tr['low']:.3f}, high = {tr['high']:.3f}",
        "",
        "| zone | val share | val actual ADR | test share | test actual ADR |",
        "|---|---|---|---|---|",
    ]
    for z in ZONES:
        v, t = m["val_zones"][z], m["test_zones"][z]
        lines.append(f"| {z} | {v['share']:.1%} | {_rate(v)} | {t['share']:.1%} | {_rate(t)} |")
    return "\n".join(lines)
