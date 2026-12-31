"""
db/migrate_frontend_auth_schema.py

Frontend build (Day 17/18) - adds the one column create_all() can never
add to an EXISTING table: users.employee_id, which maps a login identity
to NL2SQL's row-level-security user_context (nl2sql.access_control).
Nothing else about the users table changes - it already existed, unused
until now, with email/hashed_password/role/created_at.

Safe to re-run: checks via SQLAlchemy's inspector before doing anything,
same pattern as db/migrate_day15_schema.py.

Run from the project root:
    python -m db.migrate_frontend_auth_schema
"""

from sqlalchemy import inspect, text

from db.database import engine


def _column_exists(inspector, table_name, column_name):
    return any(c["name"] == column_name for c in inspector.get_columns(table_name))


def run():
    inspector = inspect(engine)

    if not inspector.has_table("users"):
        print("users table doesn't exist yet - run db/create_tables.py first.")
        return

    if _column_exists(inspector, "users", "employee_id"):
        print("users.employee_id already exists - nothing to do.")
        return

    with engine.begin() as conn:
        conn.execute(text("ALTER TABLE users ADD COLUMN employee_id INTEGER"))
    print("Added users.employee_id (nullable INTEGER).")


if __name__ == "__main__":
    run()
