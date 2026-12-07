"""Split into train/val/test, check for PMID leakage, save as parquet, and write a manifest."""

import json
from datetime import datetime, timezone

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from ade.config import DataConfig
from ade.data import NEG_FILE, POS_FILE, build_sentence_table
from ade.provenance import git_commit, ids_fingerprint, sha256_file

SPLITS = ("train", "val", "test")


def grouped_split(
    df: pd.DataFrame, test_size: float = 0.2, val_size: float = 0.1, seed: int = 42
) -> pd.Series:
    """Return train / val / test for every row; all rows of one PMID land in the same split."""
    split = pd.Series("train", index=df.index)

    k = round(1 / test_size)
    sgkf = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    _, test_idx = next(sgkf.split(df, y=df.label, groups=df.pmid))
    split.iloc[test_idx] = "test"

    rest = df[split == "train"]
    k = round(1 / val_size)
    sgkf = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed + 1)
    _, val_pos = next(sgkf.split(rest, y=rest.label, groups=rest.pmid))
    split.loc[rest.index[val_pos]] = "val"

    return split


def check_no_leakage(df: pd.DataFrame, split: pd.Series) -> None:
    """Fail immediately if any PMID appears in two splits."""
    pmids = {s: set(df.pmid[split == s]) for s in SPLITS}
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        overlap = pmids[a] & pmids[b]
        assert not overlap, f"PMIDs found in both {a} and {b}: {sorted(overlap)[:5]}"


def prepare(cfg: DataConfig) -> dict:
    """Read -> one row per sentence -> split -> leakage check -> save parquet -> write manifest."""
    df = build_sentence_table(cfg.raw_dir)
    split = grouped_split(df, test_size=cfg.test_size, val_size=cfg.val_size, seed=cfg.seed)
    check_no_leakage(df, split)

    out_dir = cfg.processed_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    stats = {}
    for s in SPLITS:
        part = df[split == s].reset_index(drop=True)
        part.to_parquet(out_dir / f"{s}.parquet", index=False)
        stats[s] = {
            "n": int(len(part)),
            "n_pos": int(part.label.sum()),
            "prevalence": round(float(part.label.mean()), 4),
            "n_pmid": int(part.pmid.nunique()),
            "ids_sha256": ids_fingerprint(part.id),
        }
        print(f"{s:5s}  n={len(part):5d}  ADR={part.label.mean():.1%}  PMID={part.pmid.nunique()}")

    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "config": cfg.model_dump(mode="json"),
        "raw_sha256": {name: sha256_file(cfg.raw_dir / name) for name in (POS_FILE, NEG_FILE)},
        "n_total": int(len(df)),
        "splits": stats,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    print(f"[manifest] {out_dir / 'manifest.json'}")
    return manifest


def load_splits(cfg: DataConfig) -> tuple[dict[str, pd.DataFrame], dict]:
    """Load the saved splits; refuse if they were not made with this config."""
    manifest_path = cfg.processed_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"{manifest_path} not found. Run `ade prepare` first.")
    manifest = json.loads(manifest_path.read_text())
    if manifest["config"] != cfg.model_dump(mode="json"):
        raise ValueError(
            "Data in processed_dir was made with a different data config. "
            "Run `ade prepare` with this config first."
        )
    splits = {s: pd.read_parquet(cfg.processed_dir / f"{s}.parquet") for s in SPLITS}
    return splits, manifest
