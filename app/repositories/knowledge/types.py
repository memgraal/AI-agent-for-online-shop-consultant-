"""Shared types and limits for the knowledge repository."""

from dataclasses import dataclass


@dataclass(frozen=True)
class KnowledgeChunk:
    """Indexed passage with document citation metadata."""

    document_id: str
    title: str
    text: str
    source_url: str = ""
    product_sku: str = ""
    section: str = ""
    page: int | None = None
    embedding: list[float] | None = None


class KnowledgeCapacityExceeded(RuntimeError):
    """Raised rather than silently evicting indexed knowledge under load."""
