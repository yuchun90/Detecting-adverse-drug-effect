"""Split into train/val/test, check for PMID leakage, and save as parquet."""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from ade.data import RAW_DIR, build_sentence_table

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


def prepare(raw_dir: Path = RAW_DIR, out_dir: Path = PROCESSED_DIR, seed: int = 42) -> None:
    """Read -> one row per sentence -> split -> leakage check -> save as parquet."""
    df = build_sentence_table(raw_dir)
    split = grouped_split(df, seed=seed)
    check_no_leakage(df, split)

    out_dir.mkdir(parents=True, exist_ok=True)
    for s in SPLITS:
        part = df[split == s].reset_index(drop=True)
        part.to_parquet(out_dir / f"{s}.parquet", index=False)
        print(f"{s:5s}  n={len(part):5d}  ADR={part.label.mean():.1%}  PMID={part.pmid.nunique()}")


if __name__ == "__main__":
    prepare()