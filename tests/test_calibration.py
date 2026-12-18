"""Test probability calibration on simulated data whose answer is known."""

import json

import numpy as np
import pandas as pd
import pytest

from ade.calibration import apply_temperature, brier, ece, fit_temperature, logit, sigmoid
from ade.cli import main


def make_overconfident(n=20000, true_t=3.0, seed=0):
    """True probability is sigmoid(z); the model inflates the logit true_t times: overconfident."""
    rng = np.random.default_rng(seed)
    z = rng.normal(0, 2, n)
    y = (rng.random(n) < sigmoid(z)).astype(int)
    return y, sigmoid(z * true_t)


def test_logit_and_sigmoid_are_inverses():
    p = np.array([0.01, 0.3, 0.5, 0.9])
    assert sigmoid(logit(p)) == pytest.approx(p)


def test_fit_temperature_recovers_known_overconfidence():
    y, p = make_overconfident()
    assert fit_temperature(y, p) == pytest.approx(3.0, rel=0.1)


def test_temperature_keeps_ranking_and_the_midpoint():
    p = np.array([0.1, 0.4, 0.5, 0.8, 0.99])
    q = apply_temperature(p, 2.0)
    assert np.all(np.diff(q) > 0)
    assert q[2] == pytest.approx(0.5)


def test_calibration_lowers_ece():
    y, p = make_overconfident()
    t = fit_temperature(y, p)
    assert ece(y, apply_temperature(p, t)) < ece(y, p) / 2


def test_brier_known_values():
    assert brier([1, 0], [1.0, 0.0]) == 0
    assert brier([1, 0], [0.5, 0.5]) == pytest.approx(0.25)


def test_ade_calibrate_writes_report_without_touching_the_run(tmp_path):
    y, p = make_overconfident(n=2000)
    run = tmp_path / "run"
    run.mkdir()
    df = pd.DataFrame({"id": range(len(y)), "pmid": np.arange(len(y)) // 2, "label": y, "prob": p})
    df.to_parquet(run / "predictions_val.parquet")
    df.to_parquet(run / "predictions_test.parquet")
    (run / "metrics.json").write_text(json.dumps({"thresholds": {"fixed": 0.5, "val_tuned": 0.7}}))
    before = sorted(x.name for x in run.iterdir())

    out = tmp_path / "cal"
    main(["calibrate", str(run), "--out", str(out)])

    r = json.loads((out / "run.json").read_text())
    assert r["test_after"]["ece"] < r["test_before"]["ece"]
    assert sorted(x.name for x in run.iterdir()) == before
