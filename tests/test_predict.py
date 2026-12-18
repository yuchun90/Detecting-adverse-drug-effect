"""Test loading a bundle and predicting with it, using a tiny BERT."""

import json

import numpy as np
import pytest

from ade.predict import decide

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from ade.calibration import apply_temperature  # noqa: E402
from ade.predict import Predictor  # noqa: E402

VOCAB = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "the", "drug", "caused", "rash", "patient"]


@pytest.fixture
def tiny_bundle(tmp_path):
    model_dir = tmp_path / "bundle" / "model"
    model_dir.mkdir(parents=True)
    (tmp_path / "vocab.txt").write_text("\n".join(VOCAB))
    tok = transformers.BertTokenizerFast(vocab_file=str(tmp_path / "vocab.txt"))
    cfg = transformers.BertConfig(
        vocab_size=len(VOCAB),
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
        num_labels=2,
    )
    torch.manual_seed(0)
    transformers.BertForSequenceClassification(cfg).save_pretrained(model_dir)
    tok.save_pretrained(model_dir)
    meta = {
        "run": "tiny",
        "git_commit": "abc",
        "created_at": "now",
        "model_dir": "model",
        "max_length": 16,
        "temperature": 2.0,
        "threshold": 0.5,
        "triage": {"low": 0.3, "high": 0.7},
    }
    (tmp_path / "bundle" / "bundle.json").write_text(json.dumps(meta))
    return tmp_path / "bundle"


@pytest.mark.parametrize(
    "prob, expected",
    [(0.1, "NOT_ADR"), (0.3, "REVIEW"), (0.5, "REVIEW"), (0.7, "ADR"), (0.9, "ADR")],
)
def test_decide_zones_and_boundaries(prob, expected):
    assert decide(prob, low=0.3, high=0.7) == expected


def test_one_result_per_sentence_and_consistent_fields(tiny_bundle):
    p = Predictor(tiny_bundle)
    texts = ["the drug caused rash", "the patient", "rash"]
    out = p.predict(texts)
    assert [r["text"] for r in out] == texts
    for r in out:
        assert 0 <= r["prob"] <= 1
        assert r["decision"] == decide(r["prob"], 0.3, 0.7)
        assert r["label"] == int(r["prob"] >= 0.5)


def test_temperature_is_applied(tiny_bundle):
    p = Predictor(tiny_bundle)
    texts = ["the drug caused rash", "the patient"]
    raw = p.raw_proba(texts)
    calibrated = [r["prob"] for r in p.predict(texts)]
    assert calibrated == pytest.approx(apply_temperature(raw, 2.0))


def test_batching_and_padding_do_not_change_the_answer(tiny_bundle):
    p = Predictor(tiny_bundle, batch_size=2)
    texts = ["the drug caused rash", "rash", "the patient", "drug"]
    together = p.raw_proba(texts)
    alone = np.array([p.raw_proba([t])[0] for t in texts])
    assert together == pytest.approx(alone, abs=1e-5)


def test_empty_sentence_is_refused(tiny_bundle):
    with pytest.raises(ValueError, match="non-empty"):
        Predictor(tiny_bundle).predict(["the drug", "   "])
