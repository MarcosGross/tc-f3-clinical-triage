"""Testes do treino com dados sintéticos. Não acessam a rede."""

import json

import joblib
import pandas as pd
import pytest

from triage import train
from triage.config import URGENCY_LEVELS


@pytest.fixture
def toy_data() -> pd.DataFrame:
    words = {"normal": "gastric ulcer", "atencao": "brain tumor", "urgente": "cardiac arrest"}
    return pd.DataFrame(
        [(f"{words[level]} case{i % 3}", level) for level in URGENCY_LEVELS for i in range(12)],
        columns=["text", "urgency"],
    )


def test_select_best_uses_f1_macro() -> None:
    results = {
        "a": {"f1_macro_mean": 0.6, "accuracy_mean": 0.9},
        "b": {"f1_macro_mean": 0.7, "accuracy_mean": 0.5},
    }
    assert train.select_best(results) == "b"


def test_evaluate_uses_severity_order() -> None:
    class AlwaysNormal:
        def predict(self, texts):
            return ["normal"] * len(texts)

    metrics = train.evaluate(
        AlwaysNormal(), pd.Series(["x"] * 4), pd.Series(["normal", "normal", "atencao", "urgente"])
    )

    assert metrics["confusion_matrix"] == [[2, 0, 0], [1, 0, 0], [1, 0, 0]]
    assert metrics["accuracy"] == 0.5
    assert metrics["recall"] == {"normal": 1.0, "atencao": 0.0, "urgente": 0.0}


def test_train_saves_loadable_model_and_report(tmp_path, monkeypatch, toy_data) -> None:
    monkeypatch.setattr(train, "load_splits", lambda: (toy_data, toy_data))
    # Só a regressão logística, para o teste ficar rápido.
    logistic = {"logistic_regression": train.build_candidates()["logistic_regression"]}
    monkeypatch.setattr(train, "build_candidates", lambda: logistic)

    report = train.train(tmp_path / "models", tmp_path / "reports")

    model = joblib.load(tmp_path / "models" / train.MODEL_FILENAME)
    assert model.predict(["cardiac arrest"]).tolist() == ["urgente"]
    saved = json.loads((tmp_path / "reports" / train.METRICS_FILENAME).read_text("utf-8"))
    assert saved == report
