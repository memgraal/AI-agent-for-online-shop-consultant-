"""Optional local text embeddings used by the knowledge repository."""

from __future__ import annotations

from math import sqrt
from threading import Lock
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from fastembed import TextEmbedding

_model_lock = Lock()
_model: TextEmbedding | None = None
_model_name: str | None = None


def _load_model(model_name: str) -> TextEmbedding:
    global _model, _model_name
    with _model_lock:
        if _model is None or _model_name != model_name:
            from fastembed import TextEmbedding

            _model = TextEmbedding(model_name=model_name)
            _model_name = model_name
        return _model


def embed_texts(model_name: str, texts: list[str]) -> list[list[float]]:
    if not texts:
        return []
    model = _load_model(model_name)
    return [vector.tolist() for vector in model.embed(texts, batch_size=64)]


def cosine_similarity(left: list[float] | None, right: list[float] | None) -> float:
    if not left or not right or len(left) != len(right):
        return 0.0
    dot = sum(a * b for a, b in zip(left, right, strict=True))
    left_norm = sqrt(sum(value * value for value in left))
    right_norm = sqrt(sum(value * value for value in right))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return dot / (left_norm * right_norm)
