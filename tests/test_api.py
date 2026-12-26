"""Testes da API com um predictor falso: não dependem de modelo treinado."""

import pytest
from fastapi.testclient import TestClient

from triage.api import app as api
from triage.predictor import Predictor


class FakeBackend:
    classes = ["atencao", "normal", "urgente"]

    def predict_proba(self, text: str) -> list[float]:
        return [0.2, 0.1, 0.7]


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(api, "load_predictor", lambda: Predictor(FakeBackend()))
    with TestClient(api.app) as test_client:
        yield test_client


def test_predict_returns_urgency_and_probabilities(client) -> None:
    response = client.post("/predict", json={"text": "Cardiac arrest"})

    assert response.status_code == 200
    assert response.json() == {
        "urgency": "urgente",
        "probabilities": {"normal": 0.1, "atencao": 0.2, "urgente": 0.7},
    }


@pytest.mark.parametrize(
    "payload",
    [{}, {"text": None}, {"text": ""}, {"text": " \n\t"}, {"text": "\x1c"}, {"text": 123}],
)
def test_invalid_payload_returns_422(client, payload) -> None:
    assert client.post("/predict", json=payload).status_code == 422


def test_text_length_limit(client) -> None:
    at_limit = "a" * api.MAX_TEXT_LENGTH
    assert client.post("/predict", json={"text": at_limit}).status_code == 200
    assert client.post("/predict", json={"text": at_limit + "a"}).status_code == 422


def test_health(client) -> None:
    response = client.get("/health")
    assert (response.status_code, response.json()) == (200, {"status": "ok"})


def test_api_does_not_start_without_model(monkeypatch) -> None:
    def fail():
        raise FileNotFoundError("sem modelo")

    monkeypatch.setattr(api, "load_predictor", fail)
    with pytest.raises(FileNotFoundError), TestClient(api.app):
        pass
