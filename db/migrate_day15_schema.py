"""
db/migrate_day15_schema.py

One-time (and safely re-runnable) migration for Day 15's conversation-
memory redesign. Unlike create_tables.py (which only CREATEs tables that
don't exist yet), this handles the two things create_all() can never do:
renaming an EXISTING table, and adding columns to an EXISTING table that
already has real data in it.

What this does, in order:
    1. Renames messages -> rag_audit_log (Postgres preserves all existing
       rows, indexes, and - importantly - the feedback table's existing
       foreign key constraint automatically; Postgres tracks constraints
       by the table's internal OID, not its name, so a rename never
       breaks a pre-existing FK pointing at it).
    2. Adds the new columns rag_audit_log and nl2sql_audit_log need
       (turn_id, user_id, grounded, unsupported_claims).
    3. Creates the brand-new conversation_turns and tavily_audit_log
       tables via the normal create_all() mechanism (safe - no existing
       data to preserve for tables that didn't exist before).
    4. Adds the turn_id foreign key constraints now that
       conversation_turns exists to reference.

Each step is wrapped so re-running this script after a partial/previous
run is harmless - an already-applied change is detected and skipped,
not re-attempted.

Run from the project root, with Docker/Postgres up:
    python db/migrate_day15_schema.py
"""

from sqlalchemy import text, inspect

from db.database import engine, Base
from db import models  # noqa: F401  (import registers all table classes with Base)


def _table_exists(inspector, table_name: str) -> bool:
    return inspector.has_table(table_name)


def _column_exists(inspector, table_name: str, column_name: str) -> bool:
    return any(c["name"] == column_name for c in inspector.get_columns(table_name))


def _constraint_exists(inspector, table_name: str, constraint_name: str) -> bool:
    return any(
        fk["name"] == constraint_name
        for fk in inspector.get_foreign_keys(table_name)
    )


with engine.connect() as conn:
    inspector = inspect(engine)

    # --- Step 1: rename messages -> rag_audit_log ---------------------------
    if _table_exists(inspector, "messages") and not _table_exists(inspector, "rag_audit_log"):
        conn.execute(text("ALTER TABLE messages RENAME TO rag_audit_log"))
        conn.commit()
        print("Renamed messages -> rag_audit_log.")
        inspector = inspect(engine)  # refresh after the rename
    elif _table_exists(inspector, "rag_audit_log"):
        print("rag_audit_log already exists - skipping rename.")
    else:
        print("Neither messages nor rag_audit_log found - nothing to rename (fresh DB?).")

    # --- Step 2: add new columns to rag_audit_log ---------------------------
    if _table_exists(inspector, "rag_audit_log"):
        new_columns = {
            "turn_id": "INTEGER",
            "user_id": "INTEGER",
            "grounded": "BOOLEAN",
            "unsupported_claims": "TEXT",
        }
        for col_name, col_type in new_columns.items():
            if not _column_exists(inspector, "rag_audit_log", col_name):
                conn.execute(text(f"ALTER TABLE rag_audit_log ADD COLUMN {col_name} {col_type}"))
                conn.commit()
                print(f"Added rag_audit_log.{col_name}.")
            else:
                print(f"rag_audit_log.{col_name} already exists - skipping.")
        inspector = inspect(engine)

    # --- Step 2b: add new columns to nl2sql_audit_log -----------------------
    if _table_exists(inspector, "nl2sql_audit_log"):
        for col_name in ("turn_id", "user_id"):
            if not _column_exists(inspector, "nl2sql_audit_log", col_name):
                conn.execute(text(f"ALTER TABLE nl2sql_audit_log ADD COLUMN {col_name} INTEGER"))
                conn.commit()
                print(f"Added nl2sql_audit_log.{col_name}.")
            else:
                print(f"nl2sql_audit_log.{col_name} already exists - skipping.")
        inspector = inspect(engine)

# --- Step 3: create brand-new tables (conversation_turns, tavily_audit_log) --
# Safe via the normal create_all() mechanism - these tables have no
# pre-existing data, so "CREATE TABLE IF NOT EXISTS" is all that's needed.
Base.metadata.create_all(bind=engine)
print("conversation_turns / tavily_audit_log created (or already existed).")

# --- Step 4: add the turn_id foreign keys, now that conversation_turns exists --
with engine.connect() as conn:
    inspector = inspect(engine)
    fk_specs = [
        ("rag_audit_log", "fk_rag_audit_log_turn_id", "turn_id", "conversation_turns"),
        ("nl2sql_audit_log", "fk_nl2sql_audit_log_turn_id", "turn_id", "conversation_turns"),
    ]
    for table_name, constraint_name, column_name, ref_table in fk_specs:
        if _table_exists(inspector, table_name) and not _constraint_exists(inspector, table_name, constraint_name):
            conn.execute(text(
                f"ALTER TABLE {table_name} ADD CONSTRAINT {constraint_name} "
                f"FOREIGN KEY ({column_name}) REFERENCES {ref_table}(id)"
            ))
            conn.commit()
            print(f"Added FK {constraint_name} on {table_name}.{column_name}.")
        else:
            print(f"FK on {table_name}.{column_name} already exists or table missing - skipping.")

print("\nMigration complete.")
