"""Test the paired comparison with fake runs whose answers are known."""

import json

import numpy as np
import pandas as pd
import pytest

from ade.cli import main
from ade.pair import format_pair, pair

N = 40
IDS = [f"s{i}" for i in range(N)]
PMIDS = np.repeat(np.arange(N // 2), 2)
LABELS = np.array([1, 0] * (N // 2))

# A tunable model: positives score higher, but overlap with negatives
SOFT = np.empty(N)
SOFT[LABELS == 1] = np.linspace(0.2, 0.9, N // 2)
SOFT[LABELS == 0] = np.linspace(0.05, 0.5, N // 2)

# Like an LLM: says ADR for everything, 0/1 only
ALL_YES = np.ones(N)


def make_run(path, prob, thresholds, ids=IDS):
    path.mkdir()
    for split in ("val", "test"):
        pd.DataFrame(
            {"id": ids, "pmid": PMIDS, "label": LABELS, "prob": prob, "pred": 0}
        ).to_parquet(path / f"predictions_{split}.parquet")
    (path / "metrics.json").write_text(json.dumps({"thresholds": thresholds}))
    return path


def test_a_run_compared_with_itself_has_no_difference(tmp_path):
    a = make_run(tmp_path / "a", SOFT, {"fixed": 0.5, "val_tuned": 0.4})
    r = pair(a, a, reps=50)
    for m in ("precision", "recall", "f1"):
        assert r["own"][m]["diff"] == 0
        assert r["own"][m]["ci"] == [0.0, 0.0]


def test_uses_val_tuned_threshold_and_falls_back_to_fixed(tmp_path):
    a = make_run(tmp_path / "a", SOFT, {"fixed": 0.5, "val_tuned": 0.4})
    b = make_run(tmp_path / "b", ALL_YES, {"fixed": 0.5})
    r = pair(a, b, reps=50)
    assert (r["a"]["key"], r["a"]["threshold"]) == ("val_tuned", 0.4)
    assert (r["b"]["key"], r["b"]["threshold"]) == ("fixed", 0.5)


def test_matched_recall_brings_a_up_to_b(tmp_path):
    a = make_run(tmp_path / "a", SOFT, {"fixed": 0.5, "val_tuned": 0.5})
    b = make_run(tmp_path / "b", ALL_YES, {"fixed": 0.5})
    r = pair(a, b, reps=50)
    assert r["matched"]["target_recall_val"] == 1.0  # B says yes to all: recall = 1
    assert r["matched"]["metrics"]["recall"]["a"] == 1.0  # A is loosened to match
    assert r["matched"]["threshold"] < 0.5  # so its threshold moves down


def test_no_matching_when_a_only_gives_hard_labels(tmp_path):
    a = make_run(tmp_path / "a", ALL_YES, {"fixed": 0.5})
    b = make_run(tmp_path / "b", SOFT, {"fixed": 0.5, "val_tuned": 0.5})
    assert pair(a, b, reps=50)["matched"] is None


def test_refuses_runs_on_different_sentences(tmp_path):
    a = make_run(tmp_path / "a", SOFT, {"fixed": 0.5})
    b = make_run(tmp_path / "b", SOFT, {"fixed": 0.5}, ids=[f"x{i}" for i in range(N)])
    with pytest.raises(ValueError, match="same sentences"):
        pair(a, b, reps=50)


def test_format_pair_shows_both_sections(tmp_path):
    a = make_run(tmp_path / "a", SOFT, {"fixed": 0.5, "val_tuned": 0.5})
    b = make_run(tmp_path / "b", ALL_YES, {"fixed": 0.5})
    text = format_pair(pair(a, b, reps=50))
    assert "own threshold" in text and "matched to B" in text


def test_ade_pair_command_writes_report(tmp_path, capsys):
    a = make_run(tmp_path / "a", SOFT, {"fixed": 0.5, "val_tuned": 0.5})
    b = make_run(tmp_path / "b", ALL_YES, {"fixed": 0.5})
    out = tmp_path / "report.md"
    main(["pair", str(a), str(b), "--reps", "20", "--out", str(out)])
    assert "matched to B" in out.read_text()
    assert "matched to B" in capsys.readouterr().out
