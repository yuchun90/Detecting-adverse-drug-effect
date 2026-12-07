"""Load and validate YAML config files."""

from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field


class DataConfig(BaseModel):
    """Settings for data processing."""

    model_config = ConfigDict(extra="forbid")

    raw_dir: Path
    processed_dir: Path
    seed: int = 42
    test_size: float = Field(0.2, gt=0, lt=1)
    val_size: float = Field(0.1, gt=0, lt=1)


class Config(BaseModel):
    """The whole config file. Model settings will be added here later."""

    model_config = ConfigDict(extra="forbid")

    data: DataConfig


def apply_overrides(raw: dict, overrides: list[str]) -> dict:
    """Apply overrides of the form `a.b=value`, e.g. data.seed=7."""
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Override must be key=value, got {item!r}")
        key, value = item.split("=", 1)
        *parents, leaf = key.split(".")
        node = raw
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = yaml.safe_load(value)
    return raw


def load_config(path: str | Path, overrides: list[str] | None = None) -> Config:
    """Read the file -> apply overrides -> validate -> turn relative paths into absolute ones."""
    path = Path(path).resolve()
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    raw = apply_overrides(raw, overrides or [])
    cfg = Config.model_validate(raw)

    base = path.parent
    cfg.data.raw_dir = (base / cfg.data.raw_dir).resolve()
    cfg.data.processed_dir = (base / cfg.data.processed_dir).resolve()
    return cfg
