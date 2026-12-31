"""
graph/common/conversation_memory.py

Day 15/16's implementation layer - everything that reads/writes
chat_sessions and conversation_turns on behalf of v3. Centralized here
(not spread across build_multi_agent_graph.py) for the same reason every
other cross-cutting concern lives in graph/common/: one place, reused by
whatever needs it.

Fixes a real, confirmed gap along the way: chat_sessions creation used to
depend entirely on the RAG agent actually running (ask() was the only
thing that ever created a new session row) - meaning an NL2SQL-only or
Tavily-only first question never got a session_id at all, and every
subsequent question in that "conversation" would also start fresh.
get_or_create_session() below is called unconditionally, independent of
which tool a question ends up needing.

Called from: graph/v3_multi_agent/build_multi_agent_graph.py's
             ask_nexus_multiagent(), as the backbone of every write.
"""

import json

from db.database import SessionLocal
from db.models import ChatSession, ConversationTurn, TavilyAuditLog

SHORT_TERM_MEMORY_TURNS = 3
# How many PRIOR turns (not raw messages - whole question+answer turns)
# to feed back to the supervisor as short-term memory. Same bounding
# reasoning as query_service.py's old HISTORY_LIMIT: keeps the prompt
# from growing unboundedly as a conversation goes on. This REPLACES
# RAG's own retired _get_recent_history() - one mechanism, covering
# RAG/NL2SQL/Tavily turns alike, instead of a RAG-only 2-message window.


def get_or_create_session(session_id: int | None, user_id: int | None = None) -> int:
    """Returns a valid session_id - the one given, if it's real, or a
    brand-new chat_sessions row's id otherwise. Called unconditionally,
    at the very top of ask_nexus_multiagent(), BEFORE the guardrail check
    even runs - so every question, regardless of outcome, has a real
    session to attach its conversation_turns row to.
    """
    db = SessionLocal()
    try:
        if session_id:
            existing = db.query(ChatSession).filter(ChatSession.id == session_id).first()
            if existing:
                return existing.id
            # A session_id was given but doesn't match anything real -
            # degrade to creating a new one, same as query_service.py's
            # ask() already did for this exact case.

        new_session = ChatSession(user_id=user_id)
        db.add(new_session)
        db.commit()
        return new_session.id
    finally:
        db.close()


def create_pending_turn(session_id: int, user_id: int | None, user_question: str) -> int:
    """Inserts a conversation_turns row BEFORE the supervisor runs, with
    final_answer still null - this is what gives the full pipeline a
    real turn_id to pass down into rag_tool/nl2sql_tool/tavily tools
    while they run, so their own audit rows can link back to it. Call
    complete_turn() once the pipeline finishes to fill in the answer.
    """
    db = SessionLocal()
    try:
        turn = ConversationTurn(
            session_id=session_id,
            user_id=user_id,
            user_question=user_question,
            final_answer=None,
            from_cache=False,
            cache_type=None,
            blocked_by_guardrail=False,
        )
        db.add(turn)
        db.commit()
        return turn.id
    finally:
        db.close()


def complete_turn(turn_id: int, final_answer: str, extras: dict | None = None) -> None:
    """Fills in the answer on a turn created by create_pending_turn(),
    once the full pipeline has actually produced one.

    extras (Day 17/18, optional): the frontend's chart/citations/
    reasoning-trail data (nl2sql_source_log, rag_source_log,
    tavily_source_log, progress_log), JSON-serialized into the new
    extras column - this is what lets a RELOADED historical turn still
    show its chart/citations/reasoning trail, not just its answer text.
    None for any caller that doesn't have this (v1/v2, or a future
    direct call) - the column stays null, same as before this existed.
    """
    db = SessionLocal()
    try:
        turn = db.query(ConversationTurn).filter(ConversationTurn.id == turn_id).first()
        if turn:
            turn.final_answer = final_answer
            if extras is not None:
                turn.extras = json.dumps(extras, default=str)
            db.commit()
    finally:
        db.close()


def record_immediate_turn(
    session_id: int,
    user_id: int | None,
    user_question: str,
    final_answer: str,
    from_cache: bool = False,
    cache_type: str | None = None,
    blocked_by_guardrail: bool = False,
    extras: dict | None = None,
) -> int:
    """One-shot insert for the paths where everything is already known
    at once - a cache hit (exact or semantic) or a guardrail block.
    Neither of these runs any tool, so there is no turn_id to hand down
    to anything - this is purely a record that the question was asked,
    with no child rows anywhere.

    extras (feedback-pass fix): a cache hit's answer is a REPEAT of a
    previous full-pipeline run, so its own source logs (which rows, which
    SQL, which document) already exist - they were just never captured on
    THIS turn, so reloading a cache-hit turn from history showed no
    chart/citations/trail at all, even though the live display (built
    straight from the cache payload) showed them correctly in the moment.
    None for a guardrail block, which has nothing to cite.
    """
    db = SessionLocal()
    try:
        turn = ConversationTurn(
            session_id=session_id,
            user_id=user_id,
            user_question=user_question,
            final_answer=final_answer,
            from_cache=from_cache,
            cache_type=cache_type,
            blocked_by_guardrail=blocked_by_guardrail,
            extras=json.dumps(extras, default=str) if extras is not None else None,
        )
        db.add(turn)
        db.commit()
        return turn.id
    finally:
        db.close()


def get_recent_turns(session_id: int, limit: int = SHORT_TERM_MEMORY_TURNS) -> list[dict]:
    """Fetches the most recent `limit` COMPLETED turns for this session,
    oldest first - the short-term memory feed for the supervisor,
    replacing RAG's own retired per-tool history mechanism.

    Only turns with a non-null final_answer are eligible - a turn still
    mid-flight (shouldn't normally be visible to a concurrent read, but
    guards against it anyway) or one that somehow never completed is
    skipped rather than fed back as a blank answer.
    """
    db = SessionLocal()
    try:
        recent = (
            db.query(ConversationTurn)
            .filter(ConversationTurn.session_id == session_id, ConversationTurn.final_answer.isnot(None))
            .order_by(ConversationTurn.created_at.desc())
            .limit(limit)
            .all()
        )
        ordered = list(reversed(recent))
        return [{"question": t.user_question, "answer": t.final_answer} for t in ordered]
    finally:
        db.close()


def set_session_title_if_missing(session_id: int, question: str, max_len: int = 60) -> None:
    """Frontend build (Day 17/18): chat_sessions.title existed already but
    nothing ever set it, since no UI needed a human-readable session list
    before now. Sets it ONCE, from the session's first question - exactly
    what a ChatGPT/Claude-style sidebar needs to show, without a second
    table or a new column. Safe to call on every /ask request; only the
    very first call for a given session actually writes anything.
    """
    db = SessionLocal()
    try:
        session = db.query(ChatSession).filter(ChatSession.id == session_id).first()
        if session and not session.title:
            title = question if len(question) <= max_len else question[: max_len - 1] + "…"
            session.title = title
            db.commit()
    finally:
        db.close()


def log_tavily_call(
    turn_id: int,
    session_id: int,
    user_id: int | None,
    subtask: str,
    tool_called: str,
    query_sent: str | None,
    result_summary: str | None,
) -> None:
    """Persists one Tavily/MCP call - the audit trail that never existed
    before Day 15 (cache hit or miss, nothing about a Tavily call was
    ever written to the database; it only lived transiently inside one
    graph run's in-memory state)."""
    db = SessionLocal()
    try:
        db.add(TavilyAuditLog(
            turn_id=turn_id,
            session_id=session_id,
            user_id=user_id,
            subtask=subtask,
            tool_called=tool_called,
            query_sent=query_sent,
            result_summary=result_summary,
        ))
        db.commit()
    finally:
        db.close()
