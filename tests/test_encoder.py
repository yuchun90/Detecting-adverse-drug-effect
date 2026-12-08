"""Check the encoder training flow with a tiny BERT built on the spot (no network needed)."""

import json

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")

from ade.cli import main  # noqa: E402
from ade.data import build_sentence_table  # noqa: E402


def make_tiny_bert(path, texts):
    from transformers import BertConfig, BertForSequenceClassification, BertTokenizerFast

    words = set()
    for t in texts:
        words.update(t.lower().replace(".", " . ").replace("|", " | ").split())
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *sorted(words)]
    path.mkdir()
    (path / "vocab.txt").write_text("\n".join(vocab))
    BertTokenizerFast(vocab_file=str(path / "vocab.txt")).save_pretrained(path)
    config = BertConfig(
        vocab_size=len(vocab),
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=64,
        max_position_embeddings=64,
    )
    BertForSequenceClassification(config).save_pretrained(path)


def test_encoder_trains_and_writes_a_run(fake_raw, tmp_path):
    raw_dir, _ = fake_raw
    model_dir = tmp_path / "tiny-bert"
    make_tiny_bert(model_dir, build_sentence_table(raw_dir).text)

    cfg_dir = tmp_path / "configs"
    cfg_dir.mkdir()
    (cfg_dir / "base.yaml").write_text(
        f"data:\n  raw_dir: {raw_dir}\n  processed_dir: {tmp_path / 'processed'}\n"
    )
    (cfg_dir / "enc.yaml").write_text(
        "inherit: base.yaml\n"
        f"run:\n  name: enc\n  runs_dir: {tmp_path / 'runs'}\n  bootstrap_reps: 20\n"
        f"encoder:\n  model_name: {model_dir}\n  epochs: 2\n  batch_size: 16\n"
        "  lr: 0.001\n  max_length: 32\n"
    )
    main(["prepare", str(cfg_dir / "base.yaml")])
    main(["train", str(cfg_dir / "enc.yaml")])

    run = next((tmp_path / "runs").iterdir())
    assert (run / "model" / "config.json").exists()
    history = json.loads((run / "train_history.json").read_text())
    assert 1 <= len(history) <= 2
    metrics = json.loads((run / "metrics.json").read_text())
    assert 0.0 <= metrics["test"]["fixed"]["f1"] <= 1.0
