import json

import pytest

from ade.cli import main


def write_configs(tmp_path, raw_dir):
    cfg_dir = tmp_path / "configs"
    cfg_dir.mkdir()
    (cfg_dir / "base.yaml").write_text(
        f"data:\n  raw_dir: {raw_dir}\n  processed_dir: {tmp_path / 'processed'}\n"
    )
    (cfg_dir / "tfidf.yaml").write_text(
        "inherit: base.yaml\n"
        f"run:\n  name: t\n  runs_dir: {tmp_path / 'runs'}\n  bootstrap_reps: 50\n"
        "tfidf:\n  min_df: 1\n"
    )
    return cfg_dir


def test_train_writes_a_complete_run(fake_raw, tmp_path):
    raw_dir, _ = fake_raw
    cfg_dir = write_configs(tmp_path, raw_dir)
    main(["prepare", str(cfg_dir / "base.yaml")])
    main(["train", str(cfg_dir / "tfidf.yaml")])

    runs = list((tmp_path / "runs").iterdir())
    assert len(runs) == 1
    run = runs[0]
    for name in [
        "config.yaml",
        "env.json",
        "metrics.json",
        "model.joblib",
        "predictions_val.parquet",
        "predictions_test.parquet",
    ]:
        assert (run / name).exists(), name
    metrics = json.loads((run / "metrics.json").read_text())
    assert metrics["test"]["fixed"]["f1"] > 0.9  # the samples are easy to separate
    assert "ci95" in metrics["test"]["val_tuned"]


def test_train_refuses_data_made_with_another_config(fake_raw, tmp_path):
    raw_dir, _ = fake_raw
    cfg_dir = write_configs(tmp_path, raw_dir)
    main(["prepare", str(cfg_dir / "base.yaml"), "--set", "data.seed=7"])
    with pytest.raises(ValueError, match="ade prepare"):
        main(["train", str(cfg_dir / "tfidf.yaml")])
