"""Download, rotulagem de urgência e split do Medical Abstracts TC Corpus."""

import hashlib
from pathlib import Path
from urllib.request import urlopen

import pandas as pd
from sklearn.model_selection import train_test_split

from triage.config import (
    CONDITION_TO_URGENCY,
    DATASET_BASE_URL,
    DATASET_FILES,
    RAW_DATA_DIR,
    SEED,
    TEST_SIZE,
    URGENCY_LEVELS,
)
from triage.text import normalize_text

DOWNLOAD_TIMEOUT_SECONDS = 60


def _sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def download_dataset(raw_dir: Path = RAW_DATA_DIR) -> None:
    """Baixa os arquivos ausentes ou corrompidos e confere o SHA-256 de cada um.

    Raises:
        ValueError: Se o conteúdo baixado não tiver o hash esperado.
    """
    raw_dir.mkdir(parents=True, exist_ok=True)
    for filename, (remote_path, expected_hash) in DATASET_FILES.items():
        target = raw_dir / filename
        if target.exists() and _sha256(target.read_bytes()) == expected_hash:
            continue
        with urlopen(
            f"{DATASET_BASE_URL}/{remote_path}", timeout=DOWNLOAD_TIMEOUT_SECONDS
        ) as response:
            content = response.read()
        if _sha256(content) != expected_hash:
            raise ValueError(f"SHA-256 inesperado em {filename}: download corrompido ou alterado.")
        target.write_bytes(content)


def load_raw(raw_dir: Path = RAW_DATA_DIR) -> pd.DataFrame:
    """Une os dois splits oficiais e troca o número do rótulo pelo nome da condição.

    Os nomes vêm da tabela de rótulos do próprio dataset, não de números fixos no código.

    Returns:
        DataFrame com as colunas ``text`` e ``condition``.
    """
    labels = pd.read_parquet(raw_dir / "labels.parquet")
    names = labels.set_index("condition_label")["condition_name"]
    raw = pd.concat(
        [pd.read_parquet(raw_dir / name) for name in ("train.parquet", "test.parquet")],
        ignore_index=True,
    )
    return pd.DataFrame(
        {"text": raw["medical_abstract"], "condition": raw["condition_label"].map(names)}
    )


def map_urgency(conditions: pd.Series) -> pd.Series:
    """Converte nomes de condição em níveis de urgência.

    Raises:
        ValueError: Se houver condição ausente ou fora do mapeamento. Sem essa
            checagem, o pandas devolveria NaN em silêncio.
    """
    urgency = conditions.map(CONDITION_TO_URGENCY)
    if urgency.isna().any():
        unknown = conditions[urgency.isna()].unique().tolist()
        raise ValueError(f"Condições sem urgência mapeada: {unknown}")
    return urgency


def resolve_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Mantém uma linha por texto, com a maior urgência entre as repetições.

    Dois textos são iguais quando coincidem após ``normalize_text``, ou seja,
    quando o modelo os veria como a mesma entrada.

    Args:
        df: DataFrame com as colunas ``text`` e ``urgency``.
    """
    key = df["text"].map(normalize_text)
    severity = df["urgency"].map(URGENCY_LEVELS.index)
    highest = severity.groupby(key).transform("max")
    resolved = df.assign(urgency=highest.map(lambda level: URGENCY_LEVELS[level]))
    return resolved.loc[~key.duplicated()].reset_index(drop=True)


def split_dataset(
    df: pd.DataFrame, test_size: float = TEST_SIZE, seed: int = SEED
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Separa treino e teste, preservando a proporção de cada urgência."""
    train, test = train_test_split(
        df, test_size=test_size, random_state=seed, stratify=df["urgency"]
    )
    return train.reset_index(drop=True), test.reset_index(drop=True)


def load_splits(raw_dir: Path = RAW_DATA_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Executa o fluxo completo e devolve (treino, teste) com ``text`` e ``urgency``."""
    download_dataset(raw_dir)
    raw = load_raw(raw_dir)
    labeled = pd.DataFrame({"text": raw["text"], "urgency": map_urgency(raw["condition"])})
    return split_dataset(resolve_duplicates(labeled))


def main() -> None:
    """Prepara os dados e imprime a distribuição de urgência de cada split."""
    for name, split in zip(("treino", "teste"), load_splits(), strict=True):
        counts = split["urgency"].value_counts().reindex(URGENCY_LEVELS)
        summary = ", ".join(f"{level}={n} ({n / len(split):.1%})" for level, n in counts.items())
        print(f"{name}: {len(split)} textos | {summary}")


if __name__ == "__main__":
    main()
