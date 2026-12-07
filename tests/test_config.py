import pytest
from pydantic import ValidationError

from ade.cli import main
from ade.config import load_config


def write_config(path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def test_paths_are_relative_to_the_config_file(tmp_path, monkeypatch):
    cfg_path = write_config(
        tmp_path / "configs" / "c.yaml",
        "data:\n  raw_dir: ../data/raw\n  processed_dir: ../data/processed\n",
    )
    monkeypatch.chdir("/")  # pretend we run from a completely different folder
    cfg = load_config(cfg_path)
    assert cfg.data.raw_dir == (tmp_path / "data" / "raw").resolve()


def test_typo_in_field_name_is_rejected(tmp_path):
    cfg_path = write_config(
        tmp_path / "c.yaml", "data:\n  raw_dir: r\n  processed_dir: p\n  sed: 7\n"
    )
    with pytest.raises(ValidationError):
        load_config(cfg_path)


def test_override_is_applied_and_validated(tmp_path):
    cfg_path = write_config(tmp_path / "c.yaml", "data:\n  raw_dir: r\n  processed_dir: p\n")
    assert load_config(cfg_path, ["data.seed=7"]).data.seed == 7
    with pytest.raises(ValidationError):
        load_config(cfg_path, ["data.test_size=1.5"])
    with pytest.raises(ValueError, match="key=value"):
        load_config(cfg_path, ["data.seed"])


def test_cli_prepare_runs_end_to_end(fake_raw, tmp_path):
    raw_dir, _ = fake_raw
    out = tmp_path / "out"
    cfg_path = write_config(
        tmp_path / "c.yaml", f"data:\n  raw_dir: {raw_dir}\n  processed_dir: {out}\n"
    )
    main(["prepare", str(cfg_path)])
    assert (out / "manifest.json").exists()


def test_inherit_merges_nested_sections(tmp_path):
    write_config(tmp_path / "base.yaml", "data:\n  raw_dir: r\n  processed_dir: p\n  seed: 1\n")
    child = write_config(tmp_path / "child.yaml", "inherit: base.yaml\ndata:\n  seed: 7\n")
    cfg = load_config(child)
    assert cfg.data.seed == 7  # the child overrides the parent
    assert cfg.data.raw_dir == (tmp_path / "r").resolve()  # the parent's other fields survive
