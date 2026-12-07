import json

import pandas as pd
import pytest

from ade.config import DataConfig
from ade.data import build_sentence_table
from ade.prepare import SPLITS, check_no_leakage, grouped_split, prepare


def test_every_row_gets_exactly_one_split(fake_raw):
    raw_dir, _ = fake_raw
    df = build_sentence_table(raw_dir)
    split = grouped_split(df, seed=0)
    assert len(split) == len(df)
    assert set(split.unique()) == set(SPLITS)


def test_no_pmid_crosses_splits(fake_raw):
    raw_dir, _ = fake_raw
    df = build_sentence_table(raw_dir)
    split = grouped_split(df, seed=0)
    n_splits_per_pmid = split.groupby(df.pmid).nunique()
    assert (n_splits_per_pmid == 1).all()


def test_split_is_reproducible(fake_raw):
    raw_dir, _ = fake_raw
    df = build_sentence_table(raw_dir)
    assert grouped_split(df, seed=0).tolist() == grouped_split(df, seed=0).tolist()


def test_leakage_check_catches_a_leak():
    df = pd.DataFrame({"pmid": ["A", "A", "B"], "label": [1, 0, 0]})
    split = pd.Series(["train", "test", "val"])  # PMID A is in both train and test
    with pytest.raises(AssertionError, match="A"):
        check_no_leakage(df, split)


def test_prepare_writes_splits_and_manifest(fake_raw, tmp_path):
    raw_dir, expected = fake_raw
    cfg = DataConfig(raw_dir=raw_dir, processed_dir=tmp_path / "processed")
    manifest = prepare(cfg)

    for s in SPLITS:
        assert (tmp_path / "processed" / f"{s}.parquet").exists()
    on_disk = json.loads((tmp_path / "processed" / "manifest.json").read_text())
    assert on_disk == manifest

    total = expected["pos_sentences"] + expected["neg_sentences"]
    assert manifest["n_total"] == total
    assert sum(manifest["splits"][s]["n"] for s in SPLITS) == total
    assert set(manifest["raw_sha256"]) == {"DRUG-AE.rel", "ADE-NEG.txt"}
