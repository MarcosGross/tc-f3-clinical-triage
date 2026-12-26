"""Testes da interface de predição, com um modelo pequeno treinado na hora."""

import subprocess
import sys
from pathlib import Path

import joblib
import pytest

from triage.config import MODEL_FILENAME, URGENCY_LEVELS
from triage.predictor import BACKEND_ENV_VAR, Predictor, load_predictor
from triage.train import build_candidates


@pytest.fixture(scope="module")
def models_dir(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("models")
    texts = ["gastric ulcer", "brain tumor", "cardiac arrest"] * 4
    pipeline = build_candidates()["logistic_regression"].fit(texts, list(URGENCY_LEVELS) * 4)
    joblib.dump(pipeline, path / MODEL_FILENAME)
    return path


class FakeBackend:
    """Devolve probabilidades fixas e guarda o texto recebido."""

    classes = ["urgente", "normal", "atencao"]

    def predict_proba(self, text: str) -> list[float]:
        self.received = text
        return [0.7, 0.1, 0.2]


def test_probabilities_follow_class_names_not_positions() -> None:
    prediction = Predictor(FakeBackend()).predict("x")

    assert prediction.urgency == "urgente"
    assert list(prediction.probabilities.items()) == [
        ("normal", 0.1),
        ("atencao", 0.2),
        ("urgente", 0.7),
    ]


def test_backend_receives_normalized_text() -> None:
    backend = FakeBackend()
    Predictor(backend).predict("  Cardiac\n ARREST ")
    assert backend.received == "cardiac arrest"


@pytest.mark.parametrize("text", ["", " \n\t"])
def test_blank_text_raises(text: str) -> None:
    with pytest.raises(ValueError, match="vazio"):
        Predictor(FakeBackend()).predict(text)


def test_unexpected_classes_raise_on_load() -> None:
    backend = FakeBackend()
    backend.classes = ["1", "2", "3"]
    with pytest.raises(ValueError, match="Classes inesperadas"):
        Predictor(backend)


def test_sklearn_is_the_default_backend(models_dir, monkeypatch) -> None:
    monkeypatch.delenv(BACKEND_ENV_VAR, raising=False)

    prediction = load_predictor(models_dir=models_dir).predict("Cardiac ARREST")

    assert prediction.urgency == "urgente"
    assert sum(prediction.probabilities.values()) == pytest.approx(1)


@pytest.mark.parametrize(
    ("backend", "error"), [("onnx", NotImplementedError), ("tensorflow", ValueError)]
)
def test_unavailable_backend_from_env_raises(models_dir, monkeypatch, backend, error) -> None:
    monkeypatch.setenv(BACKEND_ENV_VAR, backend)
    with pytest.raises(error, match=backend):
        load_predictor(models_dir=models_dir)


def test_missing_model_explains_how_to_train(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="triage.train"):
        load_predictor("sklearn", tmp_path)


def test_prediction_works_without_training_dependencies(models_dir) -> None:
    # A imagem da API não terá pandas nem pyarrow.
    code = (
        "import sys; from pathlib import Path\n"
        "sys.modules['pandas'] = sys.modules['pyarrow'] = None\n"
        "from triage.predictor import load_predictor\n"
        "print(load_predictor('sklearn', Path(sys.argv[1])).predict('cardiac arrest').urgency)"
    )
    result = subprocess.run(
        [sys.executable, "-c", code, str(models_dir)], capture_output=True, text=True, timeout=120
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "urgente"
