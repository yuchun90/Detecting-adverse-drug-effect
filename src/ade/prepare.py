"""Split into train/val/test, check for PMID leakage, save as parquet, and write a manifest."""

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from ade.data import NEG_FILE, POS_FILE, RAW_DIR, build_sentence_table

PROCESSED_DIR = Path("data/processed")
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


# manifest

def sha256_file(path: Path) -> str:
    """Reads 1 MB at a time, so even huge files never fill memory."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def ids_fingerprint(ids) -> str:
    """Fingerprint a set of IDs, independent of their order."""
    return hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()


def git_commit() -> str | None:
    """Current commit of the code; append -dirty if there are uncommitted changes."""
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
        changes = subprocess.run(
            ["git", "status", "--porcelain"], capture_output=True, text=True, check=True
        ).stdout.strip()
        return sha + ("-dirty" if changes else "")
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def prepare(
    raw_dir: Path = RAW_DIR,
    out_dir: Path = PROCESSED_DIR,
    seed: int = 42,
    test_size: float = 0.2,
    val_size: float = 0.1,
) -> dict:
    """Read -> one row per sentence -> split -> leakage check -> save parquet -> write manifest."""
    df = build_sentence_table(raw_dir)
    split = grouped_split(df, test_size=test_size, val_size=val_size, seed=seed)
    check_no_leakage(df, split)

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
        "params": {"seed": seed, "test_size": test_size, "val_size": val_size},
        "raw_sha256": {name: sha256_file(raw_dir / name) for name in (POS_FILE, NEG_FILE)},
        "n_total": int(len(df)),
        "splits": stats,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    print(f"[manifest] {out_dir / 'manifest.json'}")
    return manifest


if __name__ == "__main__":
    prepare()