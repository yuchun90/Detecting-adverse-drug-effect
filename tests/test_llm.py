"""Test the LLM classifier with a fake API: no network, no cost."""

import json

import pandas as pd
import pytest

from ade.cli import main
from ade.config import LLMConfig
from ade.models.llm import LLMClassifier, parse_label


@pytest.mark.parametrize(
    "text, expected",
    [
        ('{"label": "ADR", "rationale": "x"}', 1),
        ('{"label": "NON_ADR", "rationale": "x"}', 0),
        ('```json\n{"label": "ADR", "rationale": "x"}\n```', 1),
        ("The answer is NON_ADR.", 0),
        ("This is an ADR.", 1),
        ("I am not sure.", None),
    ],
)
def test_parse_label(text, expected):
    assert parse_label(text) == expected


def make_cfg(tmp_path, prompt="Classify the sentence."):
    prompt_file = tmp_path / "prompt.txt"
    prompt_file.write_text(prompt)
    return LLMConfig(
        model="fake-model",
        prompt_file=prompt_file,
        cache_path=tmp_path / "cache.sqlite",
        max_retries=2,
    )


def fake_answer(messages):
    """A fake API: answers ADR when the sentence contains 'caused'."""
    text = messages[-1]["content"]
    label = "ADR" if "caused" in text else "NON_ADR"
    return {"text": json.dumps({"label": label}), "input_tokens": 10, "output_tokens": 5}


SENTENCES = pd.DataFrame({"text": ["Drug caused rash.", "Routine care.", "Drug caused fever."]})


def test_predictions_and_cache(tmp_path):
    clf = LLMClassifier(make_cfg(tmp_path), complete=fake_answer)
    assert clf.predict_proba(SENTENCES).tolist() == [1.0, 0.0, 1.0]
    assert clf.usage["calls"] == 3

    again = LLMClassifier(make_cfg(tmp_path), complete=fake_answer)
    again.predict_proba(SENTENCES)
    assert again.usage["calls"] == 0  # everything comes from the cache
    assert again.usage["cache_hits"] == 3


def test_changing_the_prompt_does_not_reuse_old_answers(tmp_path):
    LLMClassifier(make_cfg(tmp_path, "v1"), complete=fake_answer).predict_proba(SENTENCES)
    v2 = LLMClassifier(make_cfg(tmp_path, "v2"), complete=fake_answer)
    v2.predict_proba(SENTENCES)
    assert v2.usage["calls"] == 3


def test_retries_then_succeeds(tmp_path, monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)  # do not really wait in tests
    attempts = {"n": 0}

    def flaky(messages):
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise TimeoutError("network")
        return fake_answer(messages)

    clf = LLMClassifier(make_cfg(tmp_path), complete=flaky)
    assert clf.predict_proba(SENTENCES.iloc[:1]).tolist() == [1.0]
    assert attempts["n"] == 3


def test_gives_up_and_counts_the_error(tmp_path, monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)

    def always_fails(messages):
        raise TimeoutError("network")

    clf = LLMClassifier(make_cfg(tmp_path), complete=always_fails)
    assert clf.predict_proba(SENTENCES.iloc[:1]).tolist() == [0.0]
    assert clf.usage["errors"] == 1
    assert clf.cache.get(clf._key("Drug caused rash.")) is None  # failures are not cached


def test_unparsable_answers_are_counted(tmp_path):
    clf = LLMClassifier(
        make_cfg(tmp_path),
        complete=lambda m: {"text": "I am not sure.", "input_tokens": 1, "output_tokens": 1},
    )
    clf.predict_proba(SENTENCES)
    assert clf.usage["unparsed"] == 3


class FakeAPIError(Exception):
    """Mimics the openai package's errors, which carry a status_code."""

    def __init__(self, status_code):
        super().__init__(f"HTTP {status_code}")
        self.status_code = status_code


def test_payment_error_stops_immediately(tmp_path):
    attempts = {"n": 0}

    def no_credit(messages):
        attempts["n"] += 1
        raise FakeAPIError(402)

    clf = LLMClassifier(make_cfg(tmp_path), complete=no_credit)
    with pytest.raises(RuntimeError, match="402"):
        clf.predict_proba(SENTENCES)
    assert attempts["n"] == 1  # no retry, and no next sentence either


def test_bad_request_is_not_retried(tmp_path):
    attempts = {"n": 0}

    def bad_request(messages):
        attempts["n"] += 1
        raise FakeAPIError(400)

    clf = LLMClassifier(make_cfg(tmp_path), complete=bad_request)
    assert clf.predict_proba(SENTENCES.iloc[:1]).tolist() == [0.0]
    assert attempts["n"] == 1
    assert clf.usage["errors"] == 1


def test_served_models_are_counted_on_every_path(tmp_path):
    def answer(messages):
        return {**fake_answer(messages), "model": "served-model"}

    first = LLMClassifier(make_cfg(tmp_path), complete=answer)
    first._ask("Drug caused rash.")  # new API call
    assert first.served_models == {"served-model": 1}

    again = LLMClassifier(make_cfg(tmp_path), complete=answer)
    again._ask("Drug caused rash.")  # from the cache
    assert again.usage["cache_hits"] == 1
    assert again.served_models == {"served-model": 1}


def test_llm_runs_through_ade_train(fake_raw, tmp_path, monkeypatch):
    monkeypatch.setattr("ade.models.llm.openai_complete", lambda cfg: fake_answer)
    raw_dir, _ = fake_raw
    (tmp_path / "prompt.txt").write_text("Classify.")
    cfg_dir = tmp_path / "configs"
    cfg_dir.mkdir()
    (cfg_dir / "base.yaml").write_text(
        f"data:\n  raw_dir: {raw_dir}\n  processed_dir: {tmp_path / 'processed'}\n"
    )
    (cfg_dir / "llm.yaml").write_text(
        "inherit: base.yaml\n"
        f"run:\n  name: llm\n  runs_dir: {tmp_path / 'runs'}\n"
        "  tune_threshold: false\n  bootstrap_reps: 20\n"
        f"llm:\n  model: fake\n  prompt_file: {tmp_path / 'prompt.txt'}\n"
        f"  cache_path: {tmp_path / 'cache.sqlite'}\n"
    )
    main(["prepare", str(cfg_dir / "base.yaml")])
    main(["train", str(cfg_dir / "llm.yaml")])

    run = next((tmp_path / "runs").iterdir())
    usage = json.loads((run / "llm_usage.json").read_text())
    assert usage["calls"] > 0  # save runs after prediction, so usage is not 0
    assert (run / "prompt.txt").exists()
    metrics = json.loads((run / "metrics.json").read_text())
    assert metrics["test"]["fixed"]["f1"] > 0.9
