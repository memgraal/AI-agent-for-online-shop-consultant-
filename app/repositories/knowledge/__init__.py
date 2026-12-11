"""Public interface for the knowledge repository."""

from app.repositories.knowledge.repository import (
    KnowledgeCapacityExceeded,
    KnowledgeRepository,
    knowledge_repository,
)

__all__ = ["KnowledgeCapacityExceeded", "KnowledgeRepository", "knowledge_repository"]
