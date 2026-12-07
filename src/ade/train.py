"""Train and evaluate one model; every result goes into its own run directory."""

import json
from datetime import datetime
from pathlib import Path

import pandas as pd
import yaml

from ade.config import Config
from ade.metrics import classification_metrics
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
    raise ValueError("No model section found in config (for example `tfidf:`).")


def train(cfg: Config) -> Path:
    if cfg.run is None:
        raise ValueError("Config needs a `run:` section to train a model.")

    splits, manifest = load_splits(cfg.data)
    run_dir = make_run_dir(cfg)
    (run_dir / "config.yaml").write_text(
        yaml.safe_dump(cfg.model_dump(mode="json"), sort_keys=False, allow_unicode=True)
    )

    model = build_model(cfg)
    model.fit(splits["train"])
    model.save(run_dir / "model.joblib")

    metrics = {"name": cfg.run.name, "threshold": cfg.run.threshold}
    for s in ("val", "test"):
        df = splits[s]
        prob = model.predict_proba(df)
        pred = (prob >= cfg.run.threshold).astype(int)
        preds = pd.DataFrame(
            {"id": df.id, "pmid": df.pmid, "label": df.label, "prob": prob, "pred": pred}
        )
        preds.to_parquet(run_dir / f"predictions_{s}.parquet", index=False)
        metrics[s] = classification_metrics(df.label, pred)

    env = {
        **environment(),
        "data_raw_sha256": manifest["raw_sha256"],
        "test_ids_sha256": manifest["splits"]["test"]["ids_sha256"],
    }
    (run_dir / "env.json").write_text(json.dumps(env, indent=2))
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))

    v = metrics["val"]
    print(f"[{cfg.run.name}] val  P={v['precision']:.3f}  R={v['recall']:.3f}  F1={v['f1']:.3f}")
    print(f"[run] {run_dir}")
    return run_dir
