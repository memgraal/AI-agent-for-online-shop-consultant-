"""Enable native cosine search over existing and newly uploaded embeddings."""

from alembic import op
from sqlalchemy import text

revision = "20261128_04"
down_revision = "20261128_03"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    op.execute(
        "ALTER TABLE ai_knowledge_chunks ADD COLUMN IF NOT EXISTS embedding_vec vector"
    )
    op.execute("""
        CREATE OR REPLACE FUNCTION ai_sync_knowledge_vector() RETURNS trigger
        LANGUAGE plpgsql AS $$
        BEGIN
            NEW.embedding_vec := NULL;
            IF jsonb_typeof(NEW.embedding) = 'array' THEN
                IF jsonb_array_length(NEW.embedding) NOT BETWEEN 1 AND 16000 THEN
                    RETURN NEW;
                END IF;
                BEGIN
                    NEW.embedding_vec := NEW.embedding::text::vector;
                    IF vector_norm(NEW.embedding_vec) = 0 THEN
                        NEW.embedding_vec := NULL;
                    END IF;
                EXCEPTION WHEN data_exception THEN
                    NEW.embedding_vec := NULL;
                END;
            END IF;
            RETURN NEW;
        END
        $$
    """)
    op.execute("""
        CREATE OR REPLACE TRIGGER ai_sync_knowledge_vector
        BEFORE INSERT OR UPDATE OF embedding ON ai_knowledge_chunks
        FOR EACH ROW EXECUTE FUNCTION ai_sync_knowledge_vector()
    """)
    with op.get_context().autocommit_block():
        connection = op.get_bind()
        stop: int = connection.scalar(
            text("SELECT coalesce(max(id), 0) FROM ai_knowledge_chunks")
        )
        last: int = 0
        while last < stop:
            next_id: int | None = connection.scalar(
                text("""
                WITH batch AS (
                    SELECT id FROM ai_knowledge_chunks
                    WHERE id > :last AND id <= :stop AND embedding_vec IS NULL
                      AND jsonb_typeof(embedding) = 'array'
                    ORDER BY id LIMIT 256
                ), updated AS (
                    UPDATE ai_knowledge_chunks c SET embedding = c.embedding
                    FROM batch WHERE c.id = batch.id RETURNING c.id
                )
                SELECT max(id) FROM updated
            """),
                {"last": last, "stop": stop},
            )
            if next_id is None:
                break
            last = next_id
        valid: bool | None = connection.scalar(
            text("""
            SELECT indisvalid FROM pg_index WHERE indexrelid = to_regclass('ix_knowledge_cosine_384')
        """)
        )
        if valid is False:
            op.execute("DROP INDEX CONCURRENTLY ix_knowledge_cosine_384")
        if not valid:
            op.execute("""
                CREATE INDEX CONCURRENTLY ix_knowledge_cosine_384 ON ai_knowledge_chunks
                USING hnsw ((embedding_vec::vector(384)) vector_cosine_ops)
                WHERE vector_dims(embedding_vec) = 384
            """)
        op.execute("ANALYZE ai_knowledge_chunks")


def downgrade() -> None:
    op.execute("DROP TRIGGER ai_sync_knowledge_vector ON ai_knowledge_chunks")
    op.execute("DROP FUNCTION ai_sync_knowledge_vector()")
    op.execute("ALTER TABLE ai_knowledge_chunks DROP COLUMN embedding_vec")
