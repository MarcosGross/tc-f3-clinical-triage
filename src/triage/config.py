"""Constantes do projeto: caminhos, seed, dataset e mapeamento de urgência."""

import os
from pathlib import Path

# Em instalação editável, a raiz é a do repositório. Em contêineres, onde o
# pacote fica em site-packages, defina TRIAGE_HOME.
PROJECT_ROOT = Path(os.getenv("TRIAGE_HOME", str(Path(__file__).resolve().parents[2])))
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
MODEL_FILENAME = "baseline.joblib"

SEED = 42
TEST_SIZE = 0.2

DATASET_REVISION = "d6afbd7ff4eb215db2470980023d7d7a3dfee7dc"
DATASET_BASE_URL = (
    f"https://huggingface.co/datasets/TimSchopf/medical_abstracts/resolve/{DATASET_REVISION}"
)
# Arquivo local -> (caminho no repositório do dataset, SHA-256 esperado).
DATASET_FILES: dict[str, tuple[str, str]] = {
    "train.parquet": (
        "data/train-00000-of-00001.parquet",
        "0c32fa436349619a2f95dd7338a57e896ff98e6537c71de89b053bcb24aef6b0",
    ),
    "test.parquet": (
        "data/test-00000-of-00001.parquet",
        "c4f720ada4b69e5fc8f37f4965397839d45a061d5ebb663f3bf2cce2b1209f04",
    ),
    "labels.parquet": (
        "labels/train-00000-of-00001.parquet",
        "fbb99ba9bdf58e0fb3b149483c272b7a73f04155eab5b4b042ca1150357b537a",
    ),
}

# Da menor para a maior urgência: a ordem define quem vence em textos repetidos.
URGENCY_LEVELS: tuple[str, ...] = ("normal", "atencao", "urgente")

# Premissa de projeto, NÃO regra clínica: assumimos uma urgência por categoria
# de condição. As chaves são os nomes exatos do dataset, em minúsculas.
CONDITION_TO_URGENCY: dict[str, str] = {
    "cardiovascular diseases": "urgente",
    "neoplasms": "atencao",
    "nervous system diseases": "atencao",
    "digestive system diseases": "normal",
    "general pathological conditions": "normal",
}
