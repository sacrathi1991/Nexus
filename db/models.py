"""
db/models.py

The original 7 tables from the RAG SOW (Day 5 playbook doc), plus Day 15's
conversation-memory redesign (ConversationTurn, TavilyAuditLog, and
Message renamed to RagAuditLog) - as SQLAlchemy ORM classes. Each class =
one table. create_tables.py reads these definitions and issues CREATE
TABLE statements for any that don't exist yet; existing tables being
renamed/altered (messages -> rag_audit_log, nl2sql_audit_log's new
columns) are handled by db/migrate_day15_schema.py instead, since
create_all() never alters an existing table.
"""

from datetime import datetime

from sqlalchemy import (
    Column, Integer, String, Text, Boolean, ForeignKey, DateTime, ARRAY
)
from sqlalchemy.orm import relationship
from pgvector.sqlalchemy import Vector

from db.database import Base
from config import EMBED_DIM


class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True)
    email = Column(String, unique=True, nullable=False)
    hashed_password = Column(String, nullable=False)
    role = Column(String, nullable=False, default="user")  # "user" or "admin"
    # Which Northwind employee this login identity maps to, for NL2SQL's
    # row-level security (nl2sql.access_control's user_context =
    # {"role": "admin"|"employee", "employee_id": int|None}). A plain int,
    # not a ForeignKey - Northwind lives in a SEPARATE database
    # (NORTHWIND_DATABASE_URL), so there's no real FK to declare here.
    # Only meaningful for role="user" accounts; "admin" bypasses RLS
    # entirely and ignores this.
    employee_id = Column(Integer, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)


class Document(Base):
    __tablename__ = "documents"

    id = Column(Integer, primary_key=True)
    filename = Column(String, nullable=False)
    s3_path = Column(String, nullable=False)
    file_hash = Column(String, unique=True, nullable=False, index=True)
    status = Column(String, nullable=False, default="pending")  # pending/processing/completed/failed
    department = Column(String)
    year = Column(Integer)
    doc_type = Column(String)
    uploaded_by = Column(Integer, ForeignKey("users.id"))
    uploaded_at = Column(DateTime, default=datetime.utcnow)
    last_updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    review_due_date = Column(DateTime, nullable=True)

    chunks = relationship("DocumentChunk", back_populates="document")


class DocumentChunk(Base):
    __tablename__ = "document_chunks"

    id = Column(Integer, primary_key=True)
    document_id = Column(Integer, ForeignKey("documents.id"), nullable=False)
    chunk_index = Column(Integer, nullable=False)
    chunk_text = Column(Text, nullable=False)
    embedding = Column(Vector(EMBED_DIM), nullable=False)
    department = Column(String)
    year = Column(Integer)
    doc_type = Column(String)
    is_deprecated = Column(Boolean, default=False, nullable=False)
    replaces_chunk_id = Column(Integer, ForeignKey("document_chunks.id"), nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    document = relationship("Document", back_populates="chunks")


class IngestionJob(Base):
    __tablename__ = "ingestion_jobs"

    id = Column(Integer, primary_key=True)
    document_id = Column(Integer, ForeignKey("documents.id"), nullable=False)
    triggered_by = Column(String, nullable=False)  # "s3_event" or "manual"
    started_at = Column(DateTime, default=datetime.utcnow)
    finished_at = Column(DateTime, nullable=True)
    status = Column(String, nullable=False, default="running")  # running/completed/failed
    error_message = Column(Text, nullable=True)


class ChatSession(Base):
    __tablename__ = "chat_sessions"

    id = Column(Integer, primary_key=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=True)
    # nullable, same reasoning as documents.uploaded_by — no auth system
    # built yet, so there's no real user to attach a session to. Will
    # become nullable=False once login exists and every session is
    # required to belong to a real user.
    title = Column(String, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    messages = relationship("RagAuditLog", back_populates="session")


class ConversationTurn(Base):
    """Day 15/16's parent "turn" table - one row per QUESTION asked,
    however many tools it needs underneath (RAG/NL2SQL/Tavily, any mix).
    Written on EVERY question, unconditionally - cache hit, blocked by
    the input guardrail, or a full pipeline run - this is what makes
    even a cache-hit or blocked question finally visible in the database
    at all, instead of leaving zero trace (confirmed as a real gap before
    this table existed).

    turn_id (this table's own `id`) is the key every per-tool audit table
    (rag_audit_log, nl2sql_audit_log, tavily_audit_log) links back to, so
    a compound question's RAG half and NL2SQL half can be joined as "the
    same turn" - something nl2sql_audit_log had no way to do before this.

    final_answer is nullable because, for a full-pipeline run, this row
    is inserted BEFORE the supervisor runs (so its id exists to pass down
    as turn_id to the tools), then updated with the real answer once the
    pipeline completes - see graph/common/conversation_memory.py.

    Also the source for Step 18's short-term memory: the last few turns
    for this session_id are fed back to the supervisor as context before
    the next question, replacing RAG's own retired _get_recent_history().
    """
    __tablename__ = "conversation_turns"

    id = Column(Integer, primary_key=True)
    session_id = Column(Integer, ForeignKey("chat_sessions.id"), nullable=False)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=True)
    user_question = Column(Text, nullable=False)
    final_answer = Column(Text, nullable=True)
    from_cache = Column(Boolean, nullable=False, default=False)
    cache_type = Column(String, nullable=True)  # "exact" | "semantic" | null
    blocked_by_guardrail = Column(Boolean, nullable=False, default=False)
    # Frontend build (Day 17/18) - a JSON blob (nl2sql_source_log,
    # rag_source_log, tavily_source_log, progress_log), so a question
    # reloaded from history still has its chart/citations/reasoning trail
    # - previously only ever held in memory for the one browser session
    # that asked it, gone the moment the page refreshed or a different
    # session was reloaded. Nullable - a cache-hit/guardrail-blocked turn
    # has nothing to put here, and old rows predate this column entirely.
    extras = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)


class RagAuditLog(Base):
    """RENAMED from Message (Day 15) - same role as nl2sql_audit_log, now
    that this table's real purpose (an audit trail of every RAG call,
    not just a generic chat log) is the same category of thing. Table
    itself was renamed via db/migrate_day15_schema.py, preserving all
    existing rows; this class definition just catches the model up to
    match.

    turn_id links back to the ConversationTurn this call was part of.
    grounded/unsupported_claims are Step 17's groundedness verdict -
    computed since Day 13 but never persisted anywhere until now (it
    only lived transiently in rag_source_log during one run).
    """
    __tablename__ = "rag_audit_log"

    id = Column(Integer, primary_key=True)
    session_id = Column(Integer, ForeignKey("chat_sessions.id"), nullable=False)
    turn_id = Column(Integer, ForeignKey("conversation_turns.id"), nullable=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=True)
    role = Column(String, nullable=False)  # "user" or "assistant"
    content = Column(Text, nullable=False)
    source_chunk_ids = Column(ARRAY(Integer), nullable=True)  # assistant messages only
    grounded = Column(Boolean, nullable=True)  # assistant messages only
    unsupported_claims = Column(Text, nullable=True)  # assistant messages only
    created_at = Column(DateTime, default=datetime.utcnow)

    session = relationship("ChatSession", back_populates="messages")


class TavilyAuditLog(Base):
    """NEW (Day 15) - the audit trail Tavily never had. Before this,
    zero persistent record of any Tavily/MCP call existed, cache hit or
    miss - results only ever lived transiently inside one graph run's
    in-memory state. Mirrors rag_audit_log/nl2sql_audit_log's pattern.
    """
    __tablename__ = "tavily_audit_log"

    id = Column(Integer, primary_key=True)
    turn_id = Column(Integer, ForeignKey("conversation_turns.id"), nullable=False)
    session_id = Column(Integer, ForeignKey("chat_sessions.id"), nullable=False)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=True)
    subtask = Column(Text, nullable=False)
    tool_called = Column(String, nullable=False)  # tavily_search / tavily_extract / ...
    query_sent = Column(Text, nullable=True)
    result_summary = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)


class SchemaChunk(Base):
    """One row per introspected table from the NL2SQL source DB (Northwind).

    This is the "RAG over schema" table: instead of chunk_text being a slice
    of a PDF, schema_text is a plain-English description of one table's
    columns and foreign keys. embedding lets the NL2SQL pipeline retrieve
    only the few relevant tables for a given question, instead of stuffing
    every table into every prompt — the same retrieval mechanism as
    DocumentChunk, applied to schema metadata instead of document text.

    Populated by services/schema_ingestion_service.py, via run_schema_ingestion.py.
    """
    __tablename__ = "schema_chunks"

    id = Column(Integer, primary_key=True)
    table_name = Column(String, nullable=False, unique=True)
    schema_text = Column(Text, nullable=False)
    embedding = Column(Vector(EMBED_DIM), nullable=False)
    source_db = Column(String, nullable=False, default="northwind")
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)


class NL2SQLAuditLog(Base):
    """One row per question asked through services.nl2sql_service.ask_db()
    (step 12 of the NL2SQL build sequence). Same reasoning as IngestionJob
    on the RAG side: a permanent, append-only record of what happened,
    independent of whether the underlying question succeeded or failed -
    needed for compliance (who queried what, and when) and for debugging
    (which questions needed retries, which failed, which path answered).

    Lives in the `nexus` database, NOT `northwind` - this is metadata ABOUT
    the app's own usage, not Northwind business data, same reasoning
    ChatSession/Message live in `nexus` rather than the source data's DB.

    Populated by services/nl2sql_service.py's ask_db(), after every
    question - success or failure - right before it returns.
    """
    __tablename__ = "nl2sql_audit_log"

    id = Column(Integer, primary_key=True)
    turn_id = Column(Integer, ForeignKey("conversation_turns.id"), nullable=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=True)
    question = Column(Text, nullable=False)
    user_role = Column(String, nullable=True)
    employee_id = Column(Integer, nullable=True)
    source = Column(String, nullable=False)  # "semantic_layer" or "nl2sql_generation"
    metric_used = Column(String, nullable=True)
    sql_text = Column(Text, nullable=True)
    row_count = Column(Integer, nullable=True)
    retries_used = Column(Integer, nullable=False, default=0)
    error = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)


class Feedback(Base):
    __tablename__ = "feedback"

    id = Column(Integer, primary_key=True)
    message_id = Column(Integer, ForeignKey("rag_audit_log.id"), nullable=False)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    rating = Column(String, nullable=False)  # "up" or "down"
    comment = Column(Text, nullable=True)
    status = Column(String, nullable=False, default="open")  # open/reviewed/resolved
    resolved_chunk_id = Column(Integer, ForeignKey("document_chunks.id"), nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)
