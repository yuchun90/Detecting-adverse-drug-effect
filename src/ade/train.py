"""Train and evaluate one model; every result goes into its own run directory."""

import json
from datetime import datetime
from pathlib import Path

import pandas as pd
import yaml

from ade.config import Config
from ade.metrics import best_f1_threshold, bootstrap_ci, classification_metrics
from ade.models.tfidf import TfidfLR
from ade.prepare import load_splits
from ade.provenance import environment


def make_run_dir(cfg: Config) -> Path:
    """Create a new folder per run, named "<timestamp>_<run name>"; never overwrite."""
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = cfg.run.runs_dir / f"{stamp}_{cfg.run.name}"
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def build_model(cfg: Config):
    """Build the model whose section is present in the config."""
    if cfg.tfidf is not None:
        return TfidfLR(cfg.tfidf, seed=cfg.data.seed)
    if cfg.encoder is not None:
        from ade.models.encoder import EncoderClassifier  # import torch only when needed

        return EncoderClassifier(cfg.encoder, seed=cfg.data.seed)
    if cfg.llm is not None:
        from ade.models.llm import LLMClassifier  # import openai only when needed

        return LLMClassifier(cfg.llm)

    raise ValueError("No model section found in config.")


def train(cfg: Config) -> Path:
    if cfg.run is None:
        raise ValueError("Config needs a `run:` section to train a model.")

    splits, manifest = load_splits(cfg.data)
    run_dir = make_run_dir(cfg)
    (run_dir / "config.yaml").write_text(
        yaml.safe_dump(cfg.model_dump(mode="json"), sort_keys=False, allow_unicode=True)
    )

    model = build_model(cfg)
    model.fit(splits["train"], splits["val"])

    # Keep every sentence's probability
    probs = {}
    for s in ("val", "test"):
        df = splits[s]
        probs[s] = model.predict_proba(df)
        pred = (probs[s] >= cfg.run.threshold).astype(int)
        pd.DataFrame(
            {"id": df.id, "pmid": df.pmid, "label": df.label, "prob": probs[s], "pred": pred}
        ).to_parquet(run_dir / f"predictions_{s}.parquet", index=False)

    model.save(run_dir)
    if getattr(model, "history", None):
        (run_dir / "train_history.json").write_text(json.dumps(model.history, indent=2))

    # Thresholds: the fixed one, and one chosen by looking at val ONLY
    thresholds = {"fixed": cfg.run.threshold}
    if cfg.run.tune_threshold:
        thresholds["val_tuned"] = best_f1_threshold(splits["val"].label, probs["val"])

    # Score with every threshold; add confidence intervals on test
    metrics = {"name": cfg.run.name, "thresholds": thresholds, "val": {}, "test": {}}
    for s in ("val", "test"):
        df = splits[s]
        for name, t in thresholds.items():
            pred = (probs[s] >= t).astype(int)
            m = classification_metrics(df.label, pred)
            if s == "test" and cfg.run.bootstrap_reps > 0:
                m["ci95"] = bootstrap_ci(
                    df.label, pred, df.pmid, reps=cfg.run.bootstrap_reps, seed=cfg.data.seed
                )
            metrics[s][name] = m

    env = {
        **environment(),
        "data_raw_sha256": manifest["raw_sha256"],
        "test_ids_sha256": manifest["splits"]["test"]["ids_sha256"],
    }
    (run_dir / "env.json").write_text(json.dumps(env, indent=2))
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))

    for name, t in thresholds.items():
        v = metrics["val"][name]
        print(f"[{cfg.run.name}] val  threshold={t:.3f} ({name})  F1={v['f1']:.3f}")
    print(f"[run] {run_dir}")
    return run_dir
