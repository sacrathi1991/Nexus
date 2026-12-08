"""
api/main.py

Frontend build (Day 17/18), Phase 0 - the FastAPI layer that replaces
run_chat_v3.py's CLI loop as the trigger. Streamlit (ui/streamlit_app.py)
talks to Nexus ONLY through these HTTP endpoints, never by importing
graph/services modules directly - the same separation a real deployment
needs (Streamlit and FastAPI can run as two separate processes, locally
now and on two separate AWS resources later).

v3 (ask_nexus_multiagent) is the ONLY engine wired in here - it already
has guardrails, Redis caching, conversation memory, and groundedness
checking built in. v1/v2 stay CLI-only learning artifacts; nothing here
calls them.

Run from the project root:
    uvicorn api.main:app --reload --port 8000
Interactive docs (Swagger UI), once running: http://127.0.0.1:8000/docs
"""

import json
import queue
import threading
import traceback
from datetime import datetime

from fastapi import Depends, FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from db.database import SessionLocal
from db.models import ChatSession, ConversationTurn, Feedback, NL2SQLAuditLog, RagAuditLog, TavilyAuditLog, User
from api.auth import (
    verify_password,
    create_access_token,
    get_current_user,
    build_user_context,
)
from graph.v3_multi_agent.build_multi_agent_graph import ask_nexus_multiagent
from graph.common.conversation_memory import set_session_title_if_missing

app = FastAPI(title="Nexus API", version="1.0")

# Streamlit runs as its own separate local process/port - without CORS
# allowed, the browser blocks Streamlit's own fetch calls to this API
# even though both are "yours". Open for local dev; narrow this to the
# actual deployed frontend origin once this moves to AWS.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# --- Request/response shapes --------------------------------------------
class LoginRequest(BaseModel):
    email: str
    password: str


class LoginResponse(BaseModel):
    token: str
    user_id: int
    email: str
    role: str


class AskRequest(BaseModel):
    question: str
    session_id: int | None = None


class SessionSummary(BaseModel):
    id: int
    title: str | None
    created_at: datetime


class TurnOut(BaseModel):
    question: str
    answer: str | None
    created_at: datetime
    extras: dict | None = None


# --- Routes ----------------------------------------------------------------
@app.post("/login", response_model=LoginResponse)
def login(body: LoginRequest):
    db = SessionLocal()
    try:
        user = db.query(User).filter(User.email == body.email).first()
        if not user or not verify_password(body.password, user.hashed_password):
            # Same message either way (unknown email vs. wrong password) -
            # confirming WHICH one was wrong would let an attacker enumerate
            # valid emails.
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Incorrect email or password.",
            )
        token = create_access_token(user.id, user.email, user.role, user.employee_id)
        return LoginResponse(token=token, user_id=user.id, email=user.email, role=user.role)
    finally:
        db.close()


def _run_ask(body: "AskRequest", claims: dict, on_progress=None) -> dict:
    """Shared by /ask and /ask/stream - one place that calls
    ask_nexus_multiagent() and handles a failure the same way for both,
    rather than duplicating the try/except in two routes."""
    user_context = build_user_context(claims)
    try:
        result = ask_nexus_multiagent(
            body.question,
            session_id=body.session_id,
            user_context=user_context,
            user_id=claims["user_id"],
            on_progress=on_progress,
        )
    except Exception:
        # Full traceback to THIS process's own terminal - previously, an
        # unhandled exception here just produced FastAPI's bare default
        # "Internal Server Error" with nothing to diagnose it from. Any
        # of RAG/NL2SQL/Tavily/the LLM call itself can fail transiently
        # (a slow/compound 3-tool question has more to go wrong than a
        # single-tool one) - this makes the REAL cause visible the next
        # time it happens, instead of a bare "500" with no further clue.
        print("[/ask] ERROR - see traceback below:\n" + traceback.format_exc())
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Something went wrong answering this question. Check this API server's own terminal for the full error.",
        )
    set_session_title_if_missing(result["session_id"], body.question)
    return result


@app.post("/ask")
def ask(body: AskRequest, claims: dict = Depends(get_current_user)):
    return _run_ask(body, claims)


@app.post("/ask/stream")
def ask_stream(body: AskRequest, claims: dict = Depends(get_current_user)):
    """Frontend build (Day 17/18) - live progress, not just a static
    'Thinking...' spinner. /ask (above) still exists unchanged, for a
    quick Swagger UI test or anything else that just wants the final
    result - this is the one ui/streamlit_app.py actually calls.

    ask_nexus_multiagent() is a single long, blocking synchronous call -
    to show its PROGRESS live rather than only its final result, it runs
    on a background thread here, reporting each step (the exact same text
    _emit() already prints to this process's own terminal - see that
    function's docstring) into a thread-safe queue.Queue; this route's
    generator reads that queue and yields one JSON line per step as it
    happens, finishing with one {"type": "final", ...} line carrying
    everything /ask would have returned in one shot. Newline-delimited
    JSON (NDJSON), not real Server-Sent Events - simpler to both produce
    here and consume in ui/streamlit_app.py via requests(stream=True).
    """
    progress_queue: "queue.Queue" = queue.Queue()
    result_holder: dict = {}

    def on_progress(message: str):
        progress_queue.put({"type": "progress", "message": message})

    def worker():
        try:
            result_holder["result"] = _run_ask(body, claims, on_progress=on_progress)
        except HTTPException as e:
            result_holder["error"] = e.detail
        finally:
            progress_queue.put(None)  # sentinel - no more progress coming

    threading.Thread(target=worker, daemon=True).start()

    def event_stream():
        while True:
            item = progress_queue.get()
            if item is None:
                break
            yield json.dumps(item) + "\n"
        if "error" in result_holder:
            yield json.dumps({"type": "error", "message": result_holder["error"]}) + "\n"
        else:
            yield json.dumps({"type": "final", **result_holder["result"]}) + "\n"

    return StreamingResponse(event_stream(), media_type="application/x-ndjson")


@app.get("/sessions", response_model=list[SessionSummary])
def list_sessions(claims: dict = Depends(get_current_user)):
    db = SessionLocal()
    try:
        sessions = (
            db.query(ChatSession)
            .filter(ChatSession.user_id == claims["user_id"])
            .order_by(ChatSession.created_at.desc())
            .all()
        )
        return sessions
    finally:
        db.close()


@app.get("/sessions/{session_id}/turns", response_model=list[TurnOut])
def get_session_turns(session_id: int, claims: dict = Depends(get_current_user)):
    db = SessionLocal()
    try:
        # Ownership check BEFORE returning anything - without this, any
        # logged-in user could read any OTHER user's conversation just by
        # guessing/incrementing a session_id in the URL.
        session = (
            db.query(ChatSession)
            .filter(ChatSession.id == session_id, ChatSession.user_id == claims["user_id"])
            .first()
        )
        if not session:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Session not found.")

        turns = (
            db.query(ConversationTurn)
            .filter(ConversationTurn.session_id == session_id)
            .order_by(ConversationTurn.created_at.asc())
            .all()
        )
        # Built explicitly, not returned as ORM objects directly - the
        # model's own column names (user_question/final_answer) differ
        # from the API's response shape (question/answer), so FastAPI's
        # automatic ORM-to-Pydantic serialization can't bridge them.
        return [
            TurnOut(
                question=t.user_question, answer=t.final_answer, created_at=t.created_at,
                # extras is stored as a JSON TEXT column - parsed back into
                # a dict here so the frontend gets structured data, not a
                # raw string to parse itself. None for a cache-hit/blocked
                # turn, or any turn asked before this column existed.
                extras=json.loads(t.extras) if t.extras else None,
            )
            for t in turns
        ]
    finally:
        db.close()


@app.delete("/sessions/{session_id}")
def delete_session(session_id: int, claims: dict = Depends(get_current_user)):
    """Frontend feedback pass - conversations otherwise just pile up with
    no way to remove one. Cascades by hand (children first, deepest
    first) rather than relying on ON DELETE CASCADE at the DB level,
    since the existing foreign keys were never declared with that -
    changing them now would be its own separate migration; this gets the
    same correct result without one.
    """
    db = SessionLocal()
    try:
        session = (
            db.query(ChatSession)
            .filter(ChatSession.id == session_id, ChatSession.user_id == claims["user_id"])
            .first()
        )
        if not session:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Session not found.")

        turn_ids = [row.id for row in db.query(ConversationTurn.id).filter(ConversationTurn.session_id == session_id)]
        rag_ids = [row.id for row in db.query(RagAuditLog.id).filter(RagAuditLog.session_id == session_id)]

        if rag_ids:
            # feedback.message_id -> rag_audit_log.id is NOT NULL with no
            # cascade - any feedback left on this session's RAG answers
            # must go before the rag_audit_log rows it points at.
            db.query(Feedback).filter(Feedback.message_id.in_(rag_ids)).delete(synchronize_session=False)
        db.query(RagAuditLog).filter(RagAuditLog.session_id == session_id).delete(synchronize_session=False)
        db.query(TavilyAuditLog).filter(TavilyAuditLog.session_id == session_id).delete(synchronize_session=False)
        if turn_ids:
            db.query(NL2SQLAuditLog).filter(NL2SQLAuditLog.turn_id.in_(turn_ids)).delete(synchronize_session=False)
        db.query(ConversationTurn).filter(ConversationTurn.session_id == session_id).delete(synchronize_session=False)
        db.delete(session)
        db.commit()
        return {"deleted": True}
    finally:
        db.close()
