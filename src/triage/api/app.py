"""Aplicação FastAPI: rotas de predição e de saúde."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated, Literal

from fastapi import FastAPI, Request
from pydantic import AfterValidator, BaseModel, Field

from triage.predictor import load_predictor
from triage.text import normalize_text

# O maior texto do dataset tem 596 palavras; o limite só barra entradas abusivas.
MAX_TEXT_LENGTH = 20_000


def _require_content(text: str) -> str:
    if not normalize_text(text):
        raise ValueError("O texto está vazio.")
    return text


class PredictRequest(BaseModel):
    """Texto a classificar."""

    text: Annotated[
        str,
        Field(max_length=MAX_TEXT_LENGTH, examples=["Acute myocardial infarction after surgery."]),
        AfterValidator(_require_content),
    ]


class PredictResponse(BaseModel):
    """Urgência prevista e probabilidade de cada nível."""

    urgency: Literal["normal", "atencao", "urgente"]
    probabilities: dict[str, float]


class HealthResponse(BaseModel):
    """Situação do serviço."""

    status: Literal["ok"] = "ok"


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Carrega o modelo uma vez. Se falhar, a API não sobe."""
    app.state.predictor = load_predictor()
    yield


app = FastAPI(
    title="Triagem de urgência de laudos médicos",
    description=(
        "Classifica a categoria da condição e assume uma urgência por categoria. "
        "É uma premissa de projeto, não uma avaliação clínica."
    ),
    version="0.1.0",
    lifespan=lifespan,
)


# Rota síncrona de propósito: a inferência usa CPU, e o FastAPI a executa em
# outra thread, sem travar as demais requisições.
@app.post("/predict")
def predict(payload: PredictRequest, request: Request) -> PredictResponse:
    """Classifica a urgência de um texto."""
    prediction = request.app.state.predictor.predict(payload.text)
    return PredictResponse(urgency=prediction.urgency, probabilities=prediction.probabilities)


@app.get("/health")
def health() -> HealthResponse:
    """Responde 200 quando a API está no ar, o que implica modelo carregado."""
    return HealthResponse()
