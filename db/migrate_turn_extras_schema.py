"""
db/migrate_turn_extras_schema.py

Frontend build (Day 17/18, feedback pass) - adds conversation_turns.extras,
a JSON-serialized blob (nl2sql_source_log, rag_source_log,
tavily_source_log, progress_log) so a reloaded historical conversation
can still show its chart, citations, and reasoning trail - previously
these only ever existed in the browser's live session memory, gone the
moment the page refreshed.

Safe to re-run: checks via SQLAlchemy's inspector first, same pattern as
db/migrate_day15_schema.py and db/migrate_frontend_auth_schema.py.

Run from the project root:
    python -m db.migrate_turn_extras_schema
"""

from sqlalchemy import inspect, text

from db.database import engine


def _column_exists(inspector, table_name, column_name):
    return any(c["name"] == column_name for c in inspector.get_columns(table_name))


def run():
    inspector = inspect(engine)

    if not inspector.has_table("conversation_turns"):
        print("conversation_turns doesn't exist yet - run db/create_tables.py first.")
        return

    if _column_exists(inspector, "conversation_turns", "extras"):
        print("conversation_turns.extras already exists - nothing to do.")
        return

    with engine.begin() as conn:
        conn.execute(text("ALTER TABLE conversation_turns ADD COLUMN extras TEXT"))
    print("Added conversation_turns.extras (nullable TEXT).")


if __name__ == "__main__":
    run()
