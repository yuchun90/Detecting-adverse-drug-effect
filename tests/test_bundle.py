"""Test the triage bounds and the deployment bundle on data whose answer is known."""

import json

import numpy as np
import pandas as pd
import pytest
import yaml

from ade.bundle import build_bundle, triage_bounds, zone_summary

# Three groups: low scores all negative, middle half and half, high scores all positive
P = np.array([0.05] * 10 + [0.5] * 10 + [0.95] * 10)
Y = np.array([0] * 10 + [1, 0] * 5 + [1] * 10)


def test_triage_bounds_on_known_data():
    assert triage_bounds(Y, P, max_pos_rate_low=0.02, min_precision_high=0.90) == (0.5, 0.95)


def test_zone_summary_matches_the_three_groups():
    z = zone_summary(Y, P, 0.5, 0.95)
    assert [z[k]["n"] for k in ("NOT_ADR", "REVIEW", "ADR")] == [10, 10, 10]
    assert [z[k]["ade_rate"] for k in ("NOT_ADR", "REVIEW", "ADR")] == [0.0, 0.5, 1.0]


def test_conflicting_targets_are_refused():
    with pytest.raises(ValueError, match="no review zone"):
        triage_bounds(Y, P, max_pos_rate_low=0.02, min_precision_high=0.5)


def make_run(path):
    (path / "model").mkdir(parents=True)
    (path / "model" / "config.json").write_text("{}")
    df = pd.DataFrame({"id": range(30), "pmid": range(30), "label": Y, "prob": P})
    df.to_parquet(path / "predictions_val.parquet")
    df.to_parquet(path / "predictions_test.parquet")
    (path / "config.yaml").write_text(yaml.safe_dump({"encoder": {"max_length": 128}}))
    return path


def test_build_bundle_is_self_contained_and_never_overwritten(tmp_path):
    run = make_run(tmp_path / "run")
    cal = tmp_path / "cal.json"
    cal.write_text(json.dumps({"run": "run", "temperature": 1.0, "threshold": {"calibrated": 0.5}}))
    out = tmp_path / "bundle"

    meta = build_bundle(run, cal, out)
    assert (out / "model" / "config.json").exists()  # the model was copied in
    assert json.loads((out / "bundle.json").read_text())["max_length"] == 128
    assert meta["triage"]["low"] <= meta["triage"]["high"]

    with pytest.raises(FileExistsError):
        build_bundle(run, cal, out)


def test_build_bundle_refuses_calibration_of_another_run(tmp_path):
    run = make_run(tmp_path / "run")
    cal = tmp_path / "cal.json"
    cal.write_text(
        json.dumps({"run": "other", "temperature": 1.0, "threshold": {"calibrated": 0.5}})
    )
    with pytest.raises(ValueError, match="calibration is for other"):
        build_bundle(run, cal, tmp_path / "bundle")
