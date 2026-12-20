"""Test the API with a fake Predictor: no torch and no model files needed."""

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from ade.api import MAX_SENTENCES, create_app  # noqa: E402


class FakePredictor:
    info = {"run": "fake-run", "git_commit": "abc", "threshold": 0.5}

    def predict(self, texts):
        if any(not t.strip() for t in texts):
            raise ValueError("every sentence must be a non-empty string")
        return [
            {
                "text": t,
                "prob": 0.9 if "caused" in t else 0.1,
                "decision": "ADR" if "caused" in t else "NOT_ADR",
                "label": int("caused" in t),
            }
            for t in texts
        ]


@pytest.fixture
def client():
    with TestClient(create_app(load_predictor=FakePredictor)) as c:  # "with" runs lifespan
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_info_says_which_model_is_live(client):
    assert client.get("/info").json()["run"] == "fake-run"


def test_predict_returns_one_result_per_sentence(client):
    r = client.post("/predict", json={"sentences": ["drug caused rash", "routine visit"]})
    assert r.status_code == 200
    body = r.json()
    assert body["model"] == "fake-run"
    assert [p["decision"] for p in body["predictions"]] == ["ADR", "NOT_ADR"]


@pytest.mark.parametrize(
    "payload",
    [
        {},  # missing field
        {"sentences": "drug caused rash"},  # not a list
        {"sentences": []},  # empty list
        {"sentences": ["ok"] * (MAX_SENTENCES + 1)},  # too many sentences
        {"sentences": ["x" * 2001]},  # too long
        {"sentences": ["ok"], "extra": 1},  # unknown field
    ],
)
def test_bad_requests_are_rejected_before_reaching_the_model(client, payload):
    assert client.post("/predict", json=payload).status_code == 422


def test_empty_sentence_error_is_explained(client):
    r = client.post("/predict", json={"sentences": ["drug caused rash", "   "]})
    assert r.status_code == 422
    assert "non-empty" in r.json()["detail"]
