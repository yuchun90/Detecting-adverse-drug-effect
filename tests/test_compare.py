import json

from ade.compare import compare


def make_run(path, test_ids):
    path.mkdir(parents=True)
    m = {"tp": 8, "fp": 2, "fn": 2, "tn": 8, "precision": 0.8, "recall": 0.8, "f1": 0.8}
    metrics = {"thresholds": {"fixed": 0.5, "val_tuned": 0.4}, "test": {"val_tuned": m}}
    (path / "metrics.json").write_text(json.dumps(metrics))
    (path / "env.json").write_text(json.dumps({"test_ids_sha256": test_ids}))
    return path


def test_compare_lists_runs_and_skips_non_runs(tmp_path):
    a = make_run(tmp_path / "20260101-000000_a", "same")
    b = make_run(tmp_path / "20260102-000000_b", "same")
    (tmp_path / "notes").mkdir()
    table = compare([b, tmp_path / "notes", a])
    assert table.index("_a") < table.index("_b")  # sorted by time
    assert "WARNING" not in table
    assert "Skipped" in table and "notes" in table


def test_compare_warns_when_test_sets_differ(tmp_path):
    a = make_run(tmp_path / "a", "one")
    b = make_run(tmp_path / "b", "two")
    assert "WARNING" in compare([a, b])


def test_runs_without_a_tuned_threshold_fall_back_to_fixed(tmp_path):
    a = make_run(tmp_path / "a", "same")
    llm = tmp_path / "llm"
    llm.mkdir()
    m = {"tp": 9, "fp": 5, "fn": 1, "tn": 5, "precision": 0.64, "recall": 0.9, "f1": 0.75}
    metrics = {"thresholds": {"fixed": 0.5}, "test": {"fixed": m}}
    (llm / "metrics.json").write_text(json.dumps(metrics))
    (llm / "env.json").write_text(json.dumps({"test_ids_sha256": "same"}))

    table = compare([a, llm])
    assert "| llm | 0.500 (fixed) |" in table
    assert "Skipped" not in table
