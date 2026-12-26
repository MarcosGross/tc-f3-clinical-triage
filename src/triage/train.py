"""Treino do baseline: compara classificadores, avalia o escolhido e salva o artefato."""

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, make_scorer, recall_score
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

from triage.config import (
    DATASET_REVISION,
    MODEL_FILENAME,
    MODELS_DIR,
    REPORTS_DIR,
    SEED,
    URGENCY_LEVELS,
)
from triage.data import load_splits
from triage.text import normalize_text

CV_FOLDS = 5
METRICS_FILENAME = "baseline_metrics.json"

SCORING = {
    "accuracy": "accuracy",
    "f1_macro": "f1_macro",
    "recall_urgente": make_scorer(recall_score, labels=["urgente"], average="macro"),
}


def build_candidates() -> dict[str, Pipeline]:
    """Cria os pipelines candidatos, com o mesmo TF-IDF e classes balanceadas.

    O texto deve chegar já normalizado por ``normalize_text``; por isso o TF-IDF
    não converte para minúsculas.
    """
    classifiers = {
        "random_forest": RandomForestClassifier(
            n_estimators=200, class_weight="balanced", random_state=SEED
        ),
        "logistic_regression": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=SEED
        ),
    }
    return {
        name: Pipeline(
            [
                ("tfidf", TfidfVectorizer(lowercase=False, min_df=2, max_features=20_000)),
                ("classifier", classifier),
            ]
        )
        for name, classifier in classifiers.items()
    }


def compare_candidates(
    candidates: dict[str, Pipeline], texts: pd.Series, urgency: pd.Series, folds: int = CV_FOLDS
) -> dict[str, dict[str, float]]:
    """Avalia cada candidato por validação cruzada, usando só os dados de treino.

    Returns:
        Média e desvio padrão de cada métrica, por candidato.
    """
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=SEED)
    results = {}
    for name, pipeline in candidates.items():
        scores = cross_validate(
            pipeline, texts, urgency, cv=cv, scoring=SCORING, n_jobs=folds, error_score="raise"
        )
        results[name] = {
            f"{metric}_{stat}": float(getattr(scores[f"test_{metric}"], stat)())
            for metric in SCORING
            for stat in ("mean", "std")
        }
    return results


def select_best(cv_results: dict[str, dict[str, float]]) -> str:
    """Devolve o candidato com o maior F1 macro médio."""
    return max(cv_results, key=lambda name: cv_results[name]["f1_macro_mean"])


def evaluate(model: Pipeline, texts: pd.Series, urgency: pd.Series) -> dict[str, Any]:
    """Calcula as métricas finais; a matriz de confusão segue ``URGENCY_LEVELS``."""
    labels = list(URGENCY_LEVELS)
    predicted = model.predict(texts)
    recalls = recall_score(urgency, predicted, labels=labels, average=None)
    return {
        "accuracy": float(accuracy_score(urgency, predicted)),
        "f1_macro": float(f1_score(urgency, predicted, labels=labels, average="macro")),
        "recall": {label: float(value) for label, value in zip(labels, recalls, strict=True)},
        "confusion_matrix": confusion_matrix(urgency, predicted, labels=labels).tolist(),
    }


def print_report(report: dict[str, Any]) -> None:
    """Imprime a comparação, as métricas de teste e a matriz de confusão."""
    print(f"Validação cruzada ({report['cv_folds']} folds, só treino):")
    for name, scores in report["cross_validation"].items():
        summary = " | ".join(
            f"{metric}={scores[f'{metric}_mean']:.4f} ± {scores[f'{metric}_std']:.4f}"
            for metric in SCORING
        )
        print(f"  {name}: {summary}")
    test = report["test"]
    print(f"\nEscolhido por F1 macro: {report['selected_model']}")
    print(f"Teste: accuracy={test['accuracy']:.4f} | f1_macro={test['f1_macro']:.4f}")
    print("Recall: " + " | ".join(f"{label}={v:.4f}" for label, v in test["recall"].items()))
    matrix = pd.DataFrame(test["confusion_matrix"], index=URGENCY_LEVELS, columns=URGENCY_LEVELS)
    print(f"\nMatriz de confusão (linha = real, coluna = previsto):\n{matrix}")


def train(models_dir: Path = MODELS_DIR, reports_dir: Path = REPORTS_DIR) -> dict[str, Any]:
    """Executa o treino completo e salva o modelo e o relatório de métricas.

    O conjunto de teste só é usado depois da escolha, para não influenciá-la.
    """
    train_df, test_df = load_splits()
    train_texts = train_df["text"].map(normalize_text)
    test_texts = test_df["text"].map(normalize_text)

    candidates = build_candidates()
    cv_results = compare_candidates(candidates, train_texts, train_df["urgency"])
    selected = select_best(cv_results)
    model = candidates[selected].fit(train_texts, train_df["urgency"])

    report = {
        "selected_model": selected,
        "seed": SEED,
        "dataset_revision": DATASET_REVISION,
        "sklearn_version": sklearn.__version__,
        "train_size": len(train_df),
        "test_size": len(test_df),
        "cv_folds": CV_FOLDS,
        "cross_validation": cv_results,
        "test": evaluate(model, test_texts, test_df["urgency"]),
    }

    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, models_dir / MODEL_FILENAME)
    (reports_dir / METRICS_FILENAME).write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
    )
    return report


def main() -> None:
    """Treina o baseline e imprime o relatório."""
    print_report(train())
    print(f"\nModelo: {MODELS_DIR / MODEL_FILENAME}")
    print(f"Métricas: {REPORTS_DIR / METRICS_FILENAME}")


if __name__ == "__main__":
    main()
