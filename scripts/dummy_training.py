"""Treino de sanidade do CI: falha rápido se o código de treino quebrar.

Usa textos sintéticos, sem baixar o dataset, e passa pelas mesmas funções de
preparo e de treino do projeto. Não mede a qualidade do modelo real.
"""

import argparse
import json
import os
from pathlib import Path

import joblib
import pandas as pd
import sklearn

from triage.config import MODEL_FILENAME, URGENCY_LEVELS
from triage.data import map_urgency, resolve_duplicates, split_dataset
from triage.text import normalize_text
from triage.train import build_candidates

METADATA_FILENAME = "ci_model.json"
SAVED_CANDIDATE = "logistic_regression"
TEXTS_PER_CONDITION = 20
# Os textos são fáceis de separar: errar mais que isso indica defeito no código.
MIN_ACCURACY = 0.9

TERMS_BY_CONDITION = {
    "cardiovascular diseases": "cardiac arrest",
    "neoplasms": "malignant tumor",
    "nervous system diseases": "cerebral seizure",
    "digestive system diseases": "gastric ulcer",
    "general pathological conditions": "chronic inflammation",
}


def build_synthetic_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Cria textos no formato do dataset e os prepara como no treino real.

    Raises:
        ValueError: Se o preparo perder linhas, colunas ou níveis de urgência.
    """
    raw = pd.DataFrame(
        [
            (f"{term} patient {i}", condition)
            for condition, term in TERMS_BY_CONDITION.items()
            for i in range(TEXTS_PER_CONDITION)
        ],
        columns=["text", "condition"],
    )
    labeled = pd.DataFrame({"text": raw["text"], "urgency": map_urgency(raw["condition"])})
    train, test = split_dataset(resolve_duplicates(labeled))
    for split in (train, test):
        if split.isna().any().any() or set(split["urgency"]) != set(URGENCY_LEVELS):
            raise ValueError("Dados sintéticos fora do contrato: há nulos ou faltam urgências.")
    if len(train) + len(test) != len(raw):
        raise ValueError("O preparo dos dados perdeu linhas.")
    return train, test


def run(output_dir: Path, commit_sha: str) -> dict[str, object]:
    """Treina todos os candidatos e salva um deles, identificado pelo commit.

    Raises:
        FileExistsError: Se já houver modelo no destino, para não apagar um treino real.
        ValueError: Se algum candidato não aprender os dados sintéticos.
    """
    model_path = output_dir / MODEL_FILENAME
    if model_path.exists():
        raise FileExistsError(f"Já existe um modelo em {model_path}. Use outro --output-dir.")

    train, test = build_synthetic_data()
    accuracy = {}
    candidates = build_candidates()
    for name, pipeline in candidates.items():
        pipeline.fit(train["text"].map(normalize_text), train["urgency"])
        predicted = pipeline.predict(test["text"].map(normalize_text))
        accuracy[name] = float((predicted == test["urgency"]).mean())
        if accuracy[name] < MIN_ACCURACY:
            raise ValueError(f"{name} não aprendeu os dados sintéticos: {accuracy[name]:.2f}")

    metadata = {
        "commit_sha": commit_sha,
        "model": SAVED_CANDIDATE,
        "sklearn_version": sklearn.__version__,
        "synthetic_accuracy": accuracy,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(candidates[SAVED_CANDIDATE], model_path)
    (output_dir / METADATA_FILENAME).write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return metadata


def main() -> None:
    """Lê os argumentos, executa o treino de sanidade e imprime o resultado."""
    parser = argparse.ArgumentParser(description="Treino de sanidade com dados sintéticos.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Pasta do modelo de teste.")
    args = parser.parse_args()
    print(json.dumps(run(args.output_dir, os.getenv("GITHUB_SHA", "local")), indent=2))


if __name__ == "__main__":
    main()
