"""Testes do mapeamento de urgência e do split. Não acessam a rede."""

import io

import pandas as pd
import pytest

from triage import data
from triage.config import CONDITION_TO_URGENCY, URGENCY_LEVELS
from triage.text import normalize_text


@pytest.mark.parametrize(
    ("condition", "expected"),
    [
        ("cardiovascular diseases", "urgente"),
        ("neoplasms", "atencao"),
        ("nervous system diseases", "atencao"),
        ("digestive system diseases", "normal"),
        ("general pathological conditions", "normal"),
    ],
)
def test_each_condition_maps_to_agreed_urgency(condition: str, expected: str) -> None:
    assert data.map_urgency(pd.Series([condition])).tolist() == [expected]


def test_mapping_covers_five_conditions_and_all_levels() -> None:
    assert len(CONDITION_TO_URGENCY) == 5
    assert set(CONDITION_TO_URGENCY.values()) == set(URGENCY_LEVELS)


@pytest.mark.parametrize("unknown", ["Neoplasms", "dermatology", None])
def test_unknown_condition_raises(unknown: str | None) -> None:
    with pytest.raises(ValueError, match="sem urgência mapeada"):
        data.map_urgency(pd.Series(["neoplasms", unknown]))


def test_load_raw_takes_names_from_label_table(tmp_path) -> None:
    # Numeração trocada de propósito: o código não pode depender de números fixos.
    pd.DataFrame(
        {"condition_label": [1, 2], "condition_name": ["cardiovascular diseases", "neoplasms"]}
    ).to_parquet(tmp_path / "labels.parquet")
    for name, label in (("train", 1), ("test", 2)):
        pd.DataFrame({"condition_label": [label], "medical_abstract": [name]}).to_parquet(
            tmp_path / f"{name}.parquet"
        )

    raw = data.load_raw(tmp_path)

    assert raw["condition"].tolist() == ["cardiovascular diseases", "neoplasms"]


@pytest.mark.parametrize("order", [["normal", "urgente", "atencao"], ["urgente", "normal"]])
def test_repeated_text_keeps_highest_urgency(order: list[str]) -> None:
    variants = ["Chest pain", "chest  PAIN", "chest pain\n"][: len(order)]
    df = pd.DataFrame({"text": [*variants, "other"], "urgency": [*order, "normal"]})

    resolved = data.resolve_duplicates(df)

    assert resolved.to_dict("list") == {
        "text": ["Chest pain", "other"],
        "urgency": ["urgente", "normal"],
    }


def test_split_is_disjoint_stratified_and_reproducible() -> None:
    # 100 textos únicos, cada um repetido com outra urgência.
    texts = [f"abstract {i}" for i in range(100)]
    first = ["normal"] * 50 + ["atencao"] * 30 + ["urgente"] * 20
    df = pd.DataFrame({"text": texts + texts, "urgency": first + ["normal"] * 100})

    train, test = data.split_dataset(data.resolve_duplicates(df))
    train_again, test_again = data.split_dataset(data.resolve_duplicates(df))

    assert not set(train["text"].map(normalize_text)) & set(test["text"].map(normalize_text))
    assert len(train) + len(test) == 100
    assert test["urgency"].value_counts().to_dict() == {"normal": 10, "atencao": 6, "urgente": 4}
    pd.testing.assert_frame_equal(train, train_again)
    pd.testing.assert_frame_equal(test, test_again)


def test_download_rejects_unexpected_content(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(data, "urlopen", lambda *args, **kwargs: io.BytesIO(b"corrompido"))

    with pytest.raises(ValueError, match="SHA-256"):
        data.download_dataset(tmp_path)

    assert not list(tmp_path.iterdir())
