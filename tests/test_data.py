import pytest

from ade.data import build_sentence_table, read_negatives, read_positive_relations


def test_reads_every_line(fake_raw):
    raw_dir, expected = fake_raw
    assert len(read_positive_relations(raw_dir / "DRUG-AE.rel")) == expected["pos_lines"]
    assert len(read_negatives(raw_dir / "ADE-NEG.txt")) == expected["neg_lines"]


def test_pipe_inside_sentence_is_kept(fake_raw):
    raw_dir, _ = fake_raw
    pos = read_positive_relations(raw_dir / "DRUG-AE.rel")
    row = pos[pos.pmid == "2001"].iloc[0]
    assert row.text == "Value a|b rose after lithium."
    assert row.effect == "toxicity"
    assert row.drug == "lithium"


def test_one_row_per_sentence(fake_raw):
    raw_dir, expected = fake_raw
    df = build_sentence_table(raw_dir)
    assert (df.label == 1).sum() == expected["pos_sentences"]
    assert (df.label == 0).sum() == expected["neg_sentences"]
    assert not df.duplicated(["pmid", "text"]).any()


def test_relations_in_same_sentence_are_merged_not_dropped(fake_raw):
    raw_dir, _ = fake_raw
    df = build_sentence_table(raw_dir)
    row = df[df.pmid == "2000"].iloc[0]
    assert row.effects == "rash; fever"
    assert row.drugs == "aspirin"


def test_negative_rows_have_same_schema(fake_raw):
    raw_dir, _ = fake_raw
    df = build_sentence_table(raw_dir)
    neg = df[df.label == 0]
    assert (neg.drugs == "").all() and (neg.effects == "").all()


def test_ids_are_unique_and_stable(fake_raw):
    raw_dir, _ = fake_raw
    a = build_sentence_table(raw_dir)
    b = build_sentence_table(raw_dir)
    assert a.id.is_unique
    assert a.id.tolist() == b.id.tolist()


def test_malformed_line_raises(tmp_path):
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    (raw_dir / "DRUG-AE.rel").write_text("123|too few|fields\n")
    with pytest.raises(ValueError, match="Expected at least 8 fields"):
        read_positive_relations(raw_dir / "DRUG-AE.rel")
