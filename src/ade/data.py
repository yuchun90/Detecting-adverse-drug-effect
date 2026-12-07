"""ADE-Corpus-V2: read the raw files and build a one-row-per-sentence table."""

import hashlib
from pathlib import Path

import pandas as pd

RAW_DIR = Path("data/raw")
POS_FILE = "DRUG-AE.rel"
NEG_FILE = "ADE-NEG.txt"


def read_positive_relations(path: Path) -> pd.DataFrame:
    """DRUG-AE.rel: one row per drug-AE relation (a sentence may appear many times)."""
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            fields = line.split("|")
            if len(fields) < 8:
                raise ValueError(f"Expected at least 8 fields, got {len(fields)}: {line[:80]!r}")
            pmid = fields[0]
            text = "|".join(fields[1:-6])
            effect, drug = fields[-6], fields[-3]
            rows.append((pmid, text, drug, effect))
    return pd.DataFrame(rows, columns=["pmid", "text", "drug", "effect"])


def read_negatives(path: Path) -> pd.DataFrame:
    """ADE-NEG.txt: one negative sentence per line, formatted as "PMID NEG sentence"."""
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            pmid, tag, text = line.split(" ", 2)
            if tag != "NEG":
                raise ValueError(f"Expected NEG, got {tag!r}")
            rows.append((pmid, text))
    return pd.DataFrame(rows, columns=["pmid", "text"])


# one row per sentence


def make_id(pmid: str, text: str) -> str:
    """Compute a stable ID from PMID + sentence."""
    return hashlib.sha1(f"{pmid}\t{text}".encode()).hexdigest()[:12]


def build_sentence_table(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Return one row per sentence: id, pmid, text, drugs, effects, label (1=ADR)."""
    pos = read_positive_relations(raw_dir / POS_FILE)
    neg = read_negatives(raw_dir / NEG_FILE)

    pos = (
        pos.groupby(["pmid", "text"], sort=False)
        .agg(
            drugs=("drug", lambda s: "; ".join(dict.fromkeys(s))),
            effects=("effect", lambda s: "; ".join(dict.fromkeys(s))),
        )
        .reset_index()
    )
    pos["label"] = 1

    neg = neg.drop_duplicates(["pmid", "text"]).copy()
    neg["label"] = 0
    neg["drugs"] = ""
    neg["effects"] = ""

    df = pd.concat([pos, neg], ignore_index=True)
    df.insert(0, "id", [make_id(p, t) for p, t in zip(df.pmid, df.text, strict=True)])
    return df


if __name__ == "__main__":
    df = build_sentence_table()
    assert df.id.is_unique, "Duplicate IDs found!"
    print(df.shape)
    print(df.label.value_counts())
