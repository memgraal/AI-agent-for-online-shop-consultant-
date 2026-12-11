import asyncio
import os
from pathlib import Path
from uuid import uuid4

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import text

from app.config import settings
from app.repositories.knowledge import persistence as knowledge_persistence
from app.repositories.knowledge import KnowledgeRepository
from app.storage.database import create_database, initialize_database


async def test_exact_sku_finds_document_even_without_lexical_hits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    url = os.getenv("TEST_POSTGRES_URL")
    if not url:
        pytest.skip("Requires a disposable TEST_POSTGRES_URL")
    monkeypatch.setattr(settings, "knowledge_semantic_search", False)
    sessions, engine = create_database(url)
    try:
        await initialize_database(engine, url)
        sku = uuid4().hex
        for repository in (KnowledgeRepository(), KnowledgeRepository(document_session_factory=sessions)):
            await repository.add_document(
                sku, "Контрольная инструкция", "Резервное питание 36 часов.",
                product_sku=sku, page=2,
            )
            result = await repository.search(f"автономность {sku}", sku.upper())
            assert isinstance(result.data, dict)
            assert result.data["results"][0]["sku"] == sku
            assert result.data["results"][0]["page"] == 2
    finally:
        await engine.dispose()


async def test_runtime_downgrade_preserves_document_history(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    url: str = os.getenv("TEST_POSTGRES_URL", "")
    if not url:
        pytest.skip("Requires a disposable TEST_POSTGRES_URL")
    sessions, engine = create_database(url)
    repository = KnowledgeRepository(document_session_factory=sessions)
    document_id = uuid4().hex
    config = Config()
    migration_dir = Path(__file__).resolve().parents[2] / "migrations"
    config.set_main_option("script_location", str(migration_dir).replace("%", "%%"))
    config.set_main_option("sqlalchemy.url", url.replace("%", "%%"))
    monkeypatch.setattr(settings, "knowledge_semantic_search", False)
    try:
        await initialize_database(engine, url)
        await repository.add_document(
            document_id, "Первая версия", "старый текст", product_sku=document_id
        )
        await repository.add_document(
            document_id, "Вторая версия", "актуальный текст", product_sku=document_id
        )
        versions = (await repository.list_document_versions(document_id)).data
        assert isinstance(versions, list) and len(versions) == 2
        async with engine.connect() as connection:
            revision = await connection.scalar(text("SELECT version_num FROM alembic_version"))

        with pytest.raises(RuntimeError, match="Cannot downgrade the runtime schema to base"):
            await asyncio.to_thread(command.downgrade, config, "base")

        async with engine.connect() as connection:
            current_revision = await connection.scalar(
                text("SELECT version_num FROM alembic_version")
            )
        assert current_revision == revision
        assert (await repository.list_document_versions(document_id)).data == versions
        result = await repository.search("актуальный", document_id)
        assert isinstance(result.data, dict)
        assert [row["title"] for row in result.data["results"]] == ["Вторая версия"]
    finally:
        await engine.dispose()


async def test_indexed_and_semantic_search_across_document_versions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    url: str = os.getenv("TEST_POSTGRES_URL", "")
    if not url:
        pytest.skip("Requires a disposable TEST_POSTGRES_URL")
    sessions, engine = create_database(url)
    repository: KnowledgeRepository = KnowledgeRepository(
        document_session_factory=sessions
    )
    sku: str = uuid4().hex
    first: str = sku + "-manual"
    second: str = sku + "-guide"
    long_term: str = "ж" * 250
    monkeypatch.setattr(settings, "knowledge_semantic_search", False)
    try:
        await initialize_database(engine, url)
        await repository.add_document(
            first, "Старая версия", "устарело", product_sku=sku
        )
        await repository.add_document(
            first, "Straße КАМЕРА-12", long_term, product_sku=sku, page=7
        )
        await repository.add_document(
            second, "Инструкция", "камера-12", product_sku=sku
        )
        result = await repository.search(
            "STRASSE камера-12 камера-12 " + long_term, sku.upper()
        )
        assert isinstance(result.data, dict)
        assert [(r["title"], r["relevance"]) for r in result.data["results"]] == [
            ("Straße КАМЕРА-12", 5),
            ("Инструкция", 1),
        ]
        assert result.data["results"][0]["page"] == 7
        obsolete_search = (await repository.search("устарело", sku)).data
        assert isinstance(obsolete_search, dict)
        assert not obsolete_search["results"]

        async with sessions.begin() as session:
            await session.execute(
                text("""
                UPDATE ai_knowledge_chunks SET search_keys = NULL, search_product = NULL,
                    embedding = '[1, 0]'::jsonb, embedding_model = :model
                WHERE document_id = :id
            """),
                {"id": second, "model": settings.knowledge_embedding_model},
            )
        legacy_search = (await repository.search("камера-12", sku)).data
        assert isinstance(legacy_search, dict)
        assert legacy_search["results"][1][
            "title"
        ] == "Инструкция"

        async with sessions.begin() as session:
            await session.execute(
                text(
                    "UPDATE ai_knowledge_chunks SET search_keys = ARRAY['камера-12', '#инструкция'] "
                    "WHERE document_id = :id"
                ),
                {"id": second},
            )

        def embed(model: str, inputs: list[str]) -> list[list[float]]:
            return [[1.0, 0.0] for _ in inputs]

        monkeypatch.setattr(settings, "knowledge_semantic_search", True)
        monkeypatch.setattr(knowledge_persistence, "embed_texts", embed)
        result = await repository.search("STRASSE", sku)
        assert isinstance(result.data, dict)
        assert [(r["title"], r["relevance"]) for r in result.data["results"]] == [
            ("Инструкция", 5),
            ("Straße КАМЕРА-12", 2),
        ]
        await repository.archive_document(second)
        archived_search = (await repository.search("безсовпадений", sku)).data
        assert isinstance(archived_search, dict)
        assert not archived_search["results"]
        await repository.restore_document(second)
        restored_search = (await repository.search("безсовпадений", sku)).data
        assert isinstance(restored_search, dict)
        assert restored_search["results"][0][
            "title"
        ] == "Инструкция"
        await repository.delete_document(second)
        deleted_search = (await repository.search("безсовпадений", sku)).data
        assert isinstance(deleted_search, dict)
        assert not deleted_search["results"]
    finally:
        await engine.dispose()


async def test_native_vectors_preserve_lexical_matches_and_model_isolation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    url: str = os.getenv("TEST_POSTGRES_URL", "")
    if not url:
        pytest.skip("Requires a disposable TEST_POSTGRES_URL")
    sessions, engine = create_database(url)
    repo: KnowledgeRepository = KnowledgeRepository(document_session_factory=sessions)
    sku: str = uuid4().hex

    def embed(model: str, inputs: list[str]) -> list[list[float]]:
        return [
            ([0.0, 1.0] if item == "кронштейн" else [1.0, 0.0]) + [0.0] * 382
            for item in inputs
        ]

    monkeypatch.setattr(settings, "knowledge_semantic_search", True)
    monkeypatch.setattr(knowledge_persistence, "embed_texts", embed)
    try:
        await initialize_database(engine, url)
        await repo.add_document(sku + "a", "АКБ", "аккумулятор", product_sku=sku)
        await repo.add_document(sku + "b", "Монтаж", "кронштейн", product_sku=sku)
        result = await repo.search("без электричества", sku)
        assert isinstance(result.data, dict)
        assert [
            (item["title"], item["relevance"]) for item in result.data["results"]
        ] == [("АКБ", 5.0)]
        monkeypatch.setattr(settings, "knowledge_embedding_model", "different-model")
        incompatible_search = (await repo.search("без электричества", sku)).data
        assert isinstance(incompatible_search, dict)
        assert not incompatible_search["results"]
        lexical = await repo.search("кронштейн", sku)
        assert isinstance(lexical.data, dict)
        assert lexical.data["results"][0]["title"] == "Монтаж"
    finally:
        await engine.dispose()
