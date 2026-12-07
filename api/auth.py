"""
api/auth.py

Frontend build (Day 17/18) - password hashing + JWT issuing/verification
for the login endpoint, and the FastAPI dependency every other protected
route uses to identify who's calling.

Deliberately hand-built rather than pulled in via a third-party auth
package (e.g. streamlit-authenticator) - same reasoning as every other
piece of Nexus: the mechanism stays understandable, not opaque. Two
small, well-known primitives do the whole job:
    bcrypt  - one-way hash the password, verify a login attempt against it
    PyJWT   - sign a small claims payload, verify it hasn't been tampered
              with or expired, on every subsequent request

No AWS service, no external identity provider - this is a complete,
self-contained mechanism. See Other_Documents/Playbook/Day 15 - Frontend
Build Plan.docx for why this is the right scope for now.

Called from: api/main.py (the only place that touches these functions).
"""

from datetime import datetime, timedelta, timezone

import bcrypt
import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from config import JWT_SECRET_KEY

JWT_ALGORITHM = "HS256"
JWT_EXPIRE_HOURS = 12
# A logged-in session is good for 12 hours - long enough for one real day
# of use without re-logging in, short enough that a leaked token doesn't
# stay valid indefinitely. Easy to change later; not meant as a final
# production value, just a reasonable default for now.

_bearer_scheme = HTTPBearer()


def hash_password(plain_password: str) -> str:
    """One-way hash for storing in users.hashed_password. bcrypt generates
    its own random salt internally - never store or manage a salt
    separately."""
    return bcrypt.hashpw(plain_password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")


def verify_password(plain_password: str, hashed_password: str) -> bool:
    """True if a login attempt's plaintext password matches the stored
    hash - used by /login, never anywhere else."""
    return bcrypt.checkpw(plain_password.encode("utf-8"), hashed_password.encode("utf-8"))


def create_access_token(user_id: int, email: str, role: str, employee_id: int | None) -> str:
    """Signs a small claims payload (who this is, and until when this
    token is valid) with JWT_SECRET_KEY. The token ITSELF carries the
    proof of identity - no server-side session store or per-request DB
    lookup is needed to trust it, only to verify the signature below."""
    payload = {
        "user_id": user_id,
        "email": email,
        "role": role,
        "employee_id": employee_id,
        "exp": datetime.now(timezone.utc) + timedelta(hours=JWT_EXPIRE_HOURS),
    }
    return jwt.encode(payload, JWT_SECRET_KEY, algorithm=JWT_ALGORITHM)


def decode_access_token(token: str) -> dict:
    """Verifies the signature and expiry, returns the claims dict.
    Raises jwt.PyJWTError (caught by get_current_user below) on anything
    invalid - expired, tampered with, or signed with a different key."""
    return jwt.decode(token, JWT_SECRET_KEY, algorithms=[JWT_ALGORITHM])


def get_current_user(
    credentials: HTTPAuthorizationCredentials = Depends(_bearer_scheme),
) -> dict:
    """FastAPI dependency - every protected route takes this as a
    parameter (Depends(get_current_user)) instead of re-checking auth
    itself. Reads the token from the "Authorization: Bearer <token>"
    header, which Streamlit sends on every request once logged in.

    Returns the same claims create_access_token() put in: user_id, email,
    role, employee_id - everything a route needs to build user_context
    and scope a query to the right user, with no extra DB round-trip.
    """
    try:
        return decode_access_token(credentials.credentials)
    except jwt.PyJWTError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired session - please log in again.",
        )


def build_user_context(claims: dict) -> dict:
    """Translates a JWT's claims into NL2SQL's own user_context shape
    (nl2sql.access_control / services/nl2sql_service.py's docstring):
        {"role": "admin" | "employee", "employee_id": int | None}
    Note the deliberate naming gap: users.role is "admin"/"user" (the
    LOGIN identity's role), but user_context's "role" key expects
    "admin"/"employee" (the ROW-LEVEL-SECURITY identity) - this function
    is the one place that gap gets bridged, so nothing downstream needs
    to know both naming schemes exist.
    """
    if claims["role"] == "admin":
        return {"role": "admin", "employee_id": None}
    return {"role": "employee", "employee_id": claims.get("employee_id")}
