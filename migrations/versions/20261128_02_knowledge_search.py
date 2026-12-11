"""Index normalized knowledge terms, including previously uploaded documents."""

from alembic import op
from sqlalchemy import text

from app.repositories.knowledge_terms import chunk_keys

revision = "20261128_02"
down_revision = "20261126_01"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        "ALTER TABLE ai_knowledge_chunks ADD COLUMN IF NOT EXISTS search_keys text[], ADD COLUMN IF NOT EXISTS search_product text"
    )
    # Release the ALTER TABLE lock before reading and backfilling older uploads.
    with op.get_context().autocommit_block():
        connection = op.get_bind()
        last_id: int = 0
        stop_id: int = connection.execute(
            text("SELECT coalesce(max(id), 0) FROM ai_knowledge_chunks")
        ).scalar_one()
        while True:
            rows = connection.execute(
                text("""
                SELECT c.id, c.text,
                       CASE WHEN v.version = d.active_version THEN d.title ELSE v.title END AS title,
                       CASE WHEN v.version = d.active_version THEN d.product_sku ELSE v.product_sku END AS product_sku
                FROM ai_knowledge_chunks c
                JOIN ai_knowledge_document_versions v ON v.id = c.version_id
                JOIN ai_knowledge_documents d ON d.document_id = c.document_id
                WHERE c.id > :last_id AND c.id <= :stop_id AND c.search_keys IS NULL
                ORDER BY c.id LIMIT 256
            """),
                {"last_id": last_id, "stop_id": stop_id},
            ).all()
            if not rows:
                break
            connection.execute(
                text("""
                UPDATE ai_knowledge_chunks SET search_keys = CAST(:keys AS text[]),
                    search_product = :product WHERE id = :id
            """),
                [
                    {
                        "keys": chunk_keys(row.title, row.text),
                        "product": f"{row.product_sku} {row.title}".casefold(),
                        "id": row.id,
                    }
                    for row in rows
                ],
            )
            last_id = rows[-1].id
        for name, definition in (
            ("ix_knowledge_search_keys", "USING gin(search_keys)"),
            ("ix_knowledge_unindexed", "(id) WHERE search_keys IS NULL"),
        ):
            valid: bool | None = connection.execute(
                text(
                    "SELECT indisvalid FROM pg_index WHERE indexrelid = to_regclass(:name)"
                ),
                {"name": name},
            ).scalar_one_or_none()
            if valid is False:
                op.execute(f"DROP INDEX CONCURRENTLY {name}")
            if not valid:
                op.execute(
                    f"CREATE INDEX CONCURRENTLY {name} ON ai_knowledge_chunks {definition}"
                )
        op.execute("ANALYZE ai_knowledge_chunks")


def downgrade() -> None:
    op.execute(
        "ALTER TABLE ai_knowledge_chunks DROP COLUMN search_keys, DROP COLUMN search_product"
    )
