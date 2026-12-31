"""
db/seed_users.py

Frontend build (Day 17/18) - creates the two login accounts needed to
test the new UI end to end, now that no signup flow exists yet
(deliberately deferred - see Day 15 - Frontend Build Plan.docx). Safe to
re-run: skips any email that already exists rather than erroring or
duplicating it.

    admin@nexus.local  / role=admin - bypasses NL2SQL row-level security
                          entirely, same as run_chat_v3.py's admin login.
    user1@nexus.local   / role=user, employee_id=4 - scoped to Margaret
                          Peacock's own orders only, same employee_id
                          run_chat_v3.py's own docstring already used as
                          its example.

Passwords are picked here as reasonable local-dev defaults, not emailed
or sent anywhere - change them any time by re-running this after editing
the two constants below (delete the existing row first, or extend this
script to update in place).

Run from the project root:
    python -m db.seed_users
"""

from db.database import SessionLocal
from db.models import User
from api.auth import hash_password

ACCOUNTS = [
    {"email": "admin@nexus.local", "password": "Admin@12345", "role": "admin", "employee_id": None},
    {"email": "user1@nexus.local", "password": "User1@12345", "role": "user", "employee_id": 4},
]


def run():
    db = SessionLocal()
    try:
        for acct in ACCOUNTS:
            existing = db.query(User).filter(User.email == acct["email"]).first()
            if existing:
                print(f"{acct['email']} already exists - skipping.")
                continue
            db.add(User(
                email=acct["email"],
                hashed_password=hash_password(acct["password"]),
                role=acct["role"],
                employee_id=acct["employee_id"],
            ))
            db.commit()
            print(f"Created {acct['email']} (role={acct['role']}, employee_id={acct['employee_id']}).")
    finally:
        db.close()


if __name__ == "__main__":
    run()
