"""Share sliding request windows and bounded client admission across API workers."""

from alembic import op

revision = "20261128_03"
down_revision = "20261128_02"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("""
        CREATE TABLE ai_rate_windows (
            client_hash bytea PRIMARY KEY,
            accepted timestamptz[] NOT NULL,
            last_seen timestamptz GENERATED ALWAYS AS (accepted[cardinality(accepted)]) STORED
        )
    """)
    op.execute("CREATE INDEX ix_rate_windows_last_seen ON ai_rate_windows(last_seen)")
    op.execute("""
        CREATE TABLE ai_rate_capacity (
            singleton boolean PRIMARY KEY CHECK (singleton),
            clients integer NOT NULL CHECK (clients >= 0)
        )
    """)
    op.execute("INSERT INTO ai_rate_capacity VALUES (true, 0)")
    op.execute("""
        CREATE FUNCTION ai_check_rate_limit(
            client_id bytea, window_seconds integer, request_limit integer, client_limit integer
        ) RETURNS integer LANGUAGE plpgsql AS $$
        DECLARE
            history timestamptz[];
            checked_at timestamptz;
            oldest timestamptz;
            duration interval := make_interval(secs => window_seconds);
            occupied integer;
            removed integer;
        BEGIN
            SELECT accepted INTO history FROM ai_rate_windows
                WHERE client_hash = client_id FOR UPDATE;
            IF NOT FOUND THEN
                -- Only first requests contend on the shared admission counter.
                SELECT clients INTO STRICT occupied FROM ai_rate_capacity
                    WHERE singleton FOR UPDATE;
                SELECT accepted INTO history FROM ai_rate_windows
                    WHERE client_hash = client_id FOR UPDATE;
                IF NOT FOUND THEN
                    checked_at := clock_timestamp();
                    DELETE FROM ai_rate_windows WHERE client_hash IN (
                        SELECT client_hash FROM ai_rate_windows
                        WHERE last_seen <= checked_at - duration
                        ORDER BY last_seen LIMIT 64 FOR UPDATE SKIP LOCKED
                    );
                    GET DIAGNOSTICS removed = ROW_COUNT;
                    occupied := occupied - removed;
                    IF occupied >= client_limit THEN
                        IF removed > 0 THEN
                            UPDATE ai_rate_capacity SET clients = occupied WHERE singleton;
                        END IF;
                        SELECT min(last_seen) INTO oldest FROM ai_rate_windows;
                        RETURN greatest(1, ceil(extract(epoch FROM oldest + duration - checked_at))::int);
                    END IF;
                    INSERT INTO ai_rate_windows(client_hash, accepted)
                        VALUES (client_id, ARRAY[checked_at]);
                    UPDATE ai_rate_capacity SET clients = occupied + 1 WHERE singleton;
                    RETURN 0;
                END IF;
            END IF;

            checked_at := clock_timestamp();
            IF history[1] <= checked_at - duration THEN
                history := ARRAY(SELECT t FROM unnest(history) t WHERE t > checked_at - duration);
            END IF;
            IF cardinality(history) >= request_limit THEN
                RETURN greatest(1, ceil(extract(epoch FROM history[1] + duration - checked_at))::int);
            END IF;
            UPDATE ai_rate_windows SET accepted = array_append(history, checked_at)
                WHERE client_hash = client_id;
            RETURN 0;
        END
        $$
    """)


def downgrade() -> None:
    op.execute("DROP FUNCTION ai_check_rate_limit(bytea, integer, integer, integer)")
    op.execute("DROP TABLE ai_rate_windows, ai_rate_capacity")
