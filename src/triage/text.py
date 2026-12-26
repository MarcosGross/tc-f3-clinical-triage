"""Normalização de texto compartilhada entre treino e inferência."""


def normalize_text(text: str) -> str:
    """Converte para minúsculas e reduz qualquer sequência de espaços a um só."""
    return " ".join(text.lower().split())
