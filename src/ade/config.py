"""Load and validate YAML config files."""

from pathlib import Path
from typing import Literal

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


class TfidfConfig(BaseModel):
    """Settings for TF-IDF + Logistic Regression."""

    model_config = ConfigDict(extra="forbid")

    ngram_max: int = Field(2, ge=1)
    min_df: int = Field(2, ge=1)
    max_features: int | None = 50_000
    sublinear_tf: bool = True
    C: float = Field(1.0, gt=0)
    class_weight: Literal["balanced"] | None = "balanced"


class EncoderConfig(BaseModel):
    """Settings for fine-tuning a Hugging Face encoder (e.g. PubMedBERT)."""

    model_config = ConfigDict(extra="forbid")

    model_name: str
    max_length: int = Field(128, ge=8)
    lr: float = Field(2e-5, gt=0)
    weight_decay: float = Field(0.01, ge=0)
    epochs: int = Field(4, ge=1)
    batch_size: int = Field(32, ge=1)
    eval_batch_size: int = Field(128, ge=1)
    warmup_ratio: float = Field(0.1, ge=0, lt=1)
    patience: int = Field(2, ge=1)


class LLMConfig(BaseModel):
    """Settings for a zero-shot LLM."""

    model_config = ConfigDict(extra="forbid")

    model: str
    base_url: str | None = None
    api_key_env: str = "OPENAI_API_KEY"
    prompt_file: Path = Path("../prompts/ade_zero_shot_v1.txt")
    temperature: float | None = None
    reasoning_effort: str | None = None
    max_retries: int = Field(5, ge=0)
    cache_path: Path = Path("../.cache/llm_cache.sqlite")


class RunConfig(BaseModel):
    """One experiment: its name, where results go, and the decision threshold."""

    model_config = ConfigDict(extra="forbid")

    name: str
    runs_dir: Path = Path("../runs")
    threshold: float = Field(0.5, gt=0, lt=1)
    tune_threshold: bool = True
    bootstrap_reps: int = Field(1000, ge=0)


class Config(BaseModel):
    """The whole config file. The run and model sections are only needed for training."""

    model_config = ConfigDict(extra="forbid")

    data: DataConfig
    run: RunConfig | None = None
    tfidf: TfidfConfig | None = None
    encoder: EncoderConfig | None = None
    llm: LLMConfig | None = None


def deep_merge(base: dict, override: dict) -> dict:
    """Lay override on top of base; where both sides are dicts, merge one level deeper."""
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def read_yaml_with_inherit(path: Path) -> dict:
    """Read YAML; if it has `inherit: parent.yaml`, read the parent first, then lay this on top."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    parent = raw.pop("inherit", None)
    if parent is None:
        return raw
    return deep_merge(read_yaml_with_inherit(path.parent / parent), raw)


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
    """Read (with inheritance) -> apply overrides -> validate -> make relative paths absolute."""
    path = Path(path).resolve()
    raw = read_yaml_with_inherit(path)
    raw = apply_overrides(raw, overrides or [])
    cfg = Config.model_validate(raw)

    base = path.parent
    cfg.data.raw_dir = (base / cfg.data.raw_dir).resolve()
    cfg.data.processed_dir = (base / cfg.data.processed_dir).resolve()
    if cfg.run is not None:
        cfg.run.runs_dir = (base / cfg.run.runs_dir).resolve()
    if cfg.llm is not None:
        cfg.llm.prompt_file = (base / cfg.llm.prompt_file).resolve()
        cfg.llm.cache_path = (base / cfg.llm.cache_path).resolve()

    return cfg
