"""Interface única de predição, independente do formato do modelo.

Este módulo roda na imagem da API: não deve importar pandas nem o código de treino.
"""

import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import joblib

from triage.config import MODEL_FILENAME, MODELS_DIR, URGENCY_LEVELS
from triage.text import normalize_text

BACKEND_ENV_VAR = "TRIAGE_BACKEND"
DEFAULT_BACKEND = "sklearn"


@dataclass(frozen=True)
class Prediction:
    """Urgência prevista e probabilidade de cada nível, na ordem de ``URGENCY_LEVELS``."""

    urgency: str
    probabilities: dict[str, float]


class Backend(Protocol):
    """Contrato de cada formato de modelo. Recebe texto já normalizado."""

    classes: Sequence[str]

    def predict_proba(self, text: str) -> Sequence[float]:
        """Devolve uma probabilidade por classe, na ordem de ``classes``."""
        ...


class SklearnBackend:
    """Executa o pipeline salvo em joblib."""

    def __init__(self, models_dir: Path) -> None:
        """Carrega o artefato.

        Raises:
            FileNotFoundError: Se o modelo ainda não foi treinado.
        """
        path = models_dir / MODEL_FILENAME
        if not path.is_file():
            raise FileNotFoundError(
                f"Modelo não encontrado em {path}. Rode antes: python -m triage.train"
            )
        self._pipeline = joblib.load(path)
        self.classes = self._pipeline.classes_.tolist()

    def predict_proba(self, text: str) -> Sequence[float]:
        """Devolve uma probabilidade por classe, na ordem de ``classes``."""
        return self._pipeline.predict_proba([text])[0].tolist()


class Predictor:
    """Classifica um texto por vez, com o mesmo caminho de código em qualquer backend."""

    def __init__(self, backend: Backend) -> None:
        """Valida as classes do modelo na carga, e não na primeira requisição.

        Raises:
            ValueError: Se as classes do modelo não forem os níveis de urgência.
        """
        if set(backend.classes) != set(URGENCY_LEVELS):
            raise ValueError(f"Classes inesperadas no modelo: {list(backend.classes)}")
        self._backend = backend

    def predict(self, text: str) -> Prediction:
        """Normaliza o texto e devolve o nível mais provável.

        Raises:
            ValueError: Se o texto estiver vazio ou só tiver espaços.
        """
        normalized = normalize_text(text)
        if not normalized:
            raise ValueError("O texto está vazio.")
        by_class = dict(
            zip(self._backend.classes, self._backend.predict_proba(normalized), strict=True)
        )
        probabilities = {level: float(by_class[level]) for level in URGENCY_LEVELS}
        return Prediction(max(probabilities, key=probabilities.__getitem__), probabilities)


def load_predictor(backend: str | None = None, models_dir: Path = MODELS_DIR) -> Predictor:
    """Carrega o predictor do backend pedido ou, sem ele, o de ``TRIAGE_BACKEND``.

    Raises:
        NotImplementedError: Se o backend for ``onnx``, previsto para a Etapa 4.
        ValueError: Se o backend for desconhecido.
    """
    name = backend or os.getenv(BACKEND_ENV_VAR) or DEFAULT_BACKEND
    if name == "sklearn":
        return Predictor(SklearnBackend(models_dir))
    if name == "onnx":
        raise NotImplementedError("Backend 'onnx' ainda não disponível. Use 'sklearn'.")
    raise ValueError(f"{BACKEND_ENV_VAR} inválido: {name!r}. Use 'sklearn' ou 'onnx'.")
