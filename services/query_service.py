"""
services/query_service.py

Orchestrates the RAG query pipeline: embed the user's question, retrieve
the most relevant chunks from document_chunks, build a prompt, ask the
LLM, and save both the question and answer as `rag_audit_log` rows — with
the assistant row's source_chunk_ids populated, since that's what makes
the Section 1.3 correction/feedback flow possible at all.

This is a plain function chain, NOT a LangGraph graph — see the discussion
on why: there's only one path right now (retrieve -> answer), so there's
no routing decision for LangGraph to make yet. That changes once NL2SQL
is added as a second path.

Day 15/16 update: the hand-built, RAG-only short-term memory this file
used to compute (_get_recent_history()/_format_history(), a last-2-
messages window fed into RAG_PROMPT's {history} slot) is RETIRED. That
job is now done once, at the supervisor level, covering RAG/NL2SQL/Tavily
turns alike - see graph/common/conversation_memory.py's get_recent_turns()
and build_multi_agent_graph.py. Running both would have been exactly the
"double-feeding" redundancy documented in Day 16.

Called from: run_query.py right now (a manual CLI trigger, same role
             run_ingestion.py played for the ingestion pipeline). Later,
             api/chat_router.py will call this same ask() function from a
             real HTTP endpoint — only the trigger changes, same pattern
             as ingestion.
"""

from db.database import SessionLocal
from db.models import DocumentChunk, ChatSession, RagAuditLog
from llm.embeddings_client import embeddings
from llm.llm_client import llm
from llm.prompts import RAG_PROMPT
from services.groundedness_check import check_groundedness

TOP_K = 5
# How many chunks to retrieve per question. A constant here (not in
# config.yaml) since it's a query-pipeline-specific tuning knob, separate
# from ingestion's CHUNK_SIZE/CHUNK_OVERLAP.


def _retrieve_top_chunks(session, question_embedding, k: int = TOP_K) -> list[DocumentChunk]:
    """Find the k chunks whose embedding is closest to the question's embedding.

    Called from: ask() below, right after the question itself is embedded.

    This is the exact query we ran by hand in SQL earlier
    (ORDER BY embedding <=> ... LIMIT k), just expressed through the ORM
    instead of raw SQL — .cosine_distance() is a method the pgvector
    Python package adds onto the embedding column.
    """
    return (
        session.query(DocumentChunk)
        .filter(DocumentChunk.is_deprecated == False)
        # Deprecated chunks (see Day 5 SOW, Section 1.3.1) are never
        # retrievable — this is the entire enforcement mechanism for the
        # "fast mitigation" step of the stale-info correction flow.
        .order_by(DocumentChunk.embedding.cosine_distance(question_embedding))
        .limit(k)
        .all()
    )


def _extract_text(content) -> str:
    """Normalize an LLM response's .content into a plain string.

    Called from: ask() below, right after llm.invoke() returns.

    Depending on the model/SDK version, LangChain's response.content can be
    EITHER a plain string (older/simpler models) OR a list of structured
    content blocks like [{"type": "text", "text": "..."}, {"type": "..."}]
    (newer Gemini models, which can attach extra metadata blocks alongside
    the actual answer text). RagAuditLog.content is a plain Text database
    column, so it must always be a string by the time it's saved — this
    function handles both shapes and always returns one.
    """
    if isinstance(content, str):
        return content

    if isinstance(content, list):
        # Pull out just the text from any block whose type is "text",
        # ignoring other block types (e.g. thought-signature metadata),
        # and join them in case the answer is split across multiple blocks.
        text_parts = [
            block.get("text", "")
            for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        ]
        return "\n".join(text_parts).strip()

    return str(content)  # fallback — shouldn't normally happen


def _build_context(chunks: list[DocumentChunk]) -> str:
    """Turn a list of DocumentChunk rows into one plain-text block to hand the LLM.

    Called from: ask() below, right after retrieval.
    """
    # Each chunk is labeled with its id so the LLM's context clearly
    # separates one chunk from the next — this isn't required by the
    # prompt itself, just makes the context more legible if you ever print
    # it while debugging.
    return "\n\n".join(f"[chunk_id={c.id}]\n{c.chunk_text}" for c in chunks)


def ask(
    question: str,
    session_id: int | None = None,
    user_id: int | None = None,
    turn_id: int | None = None,
) -> dict:
    """Answer a question using RAG, and record the conversation in the database.

    Parameters:
        question   — the user's question, as plain text
        session_id — an existing chat_sessions.id to continue, or None to start a new session
        user_id    — which user this session belongs to (nullable for now, same as
                     documents.uploaded_by — no auth system built yet)
        turn_id    — the conversation_turns.id this call belongs to (Day 15/16),
                     so rag_audit_log rows can be joined back to the parent turn.
                     None when called outside v3's turn-tracking (e.g. v1/v2).

    Returns a dict: {"answer": str, "source_chunk_ids": list[int],
    "session_id": int, "grounded": bool, "unsupported_claims": str} -
    grounded/unsupported_claims come from Step 17's groundedness check
    (services/groundedness_check.py), run against the same chunks the
    answer was generated from.
    """
    db = SessionLocal()

    # --- Step 1: get or create the chat session -------------------------
    if session_id:
        session_row = db.query(ChatSession).filter(ChatSession.id == session_id).first()
    else:
        session_row = None

    if not session_row:
        # No existing session was given (or the given id didn't match
        # anything) -> start a new conversation. In practice, v3 now
        # resolves session_id upfront (conversation_memory.py's
        # get_or_create_session()) before this is ever called, so this is
        # a fallback for direct/v1/v2 callers, not the normal path anymore.
        session_row = ChatSession(user_id=user_id, title=question[:50])
        # title is just a display label (like ChatGPT's sidebar) — using
        # the first 50 characters of the first question as a placeholder.
        db.add(session_row)
        db.commit()  # needed now so session_row.id exists for the rows below

    # --- Step 2: save the user's row ---------------------------------
    db.add(RagAuditLog(session_id=session_row.id, turn_id=turn_id, user_id=user_id, role="user", content=question))
    db.commit()

    # --- Step 3: embed the question ---------------------------------------
    question_vector = embeddings.embed_query(question)
    # embed_query() (singular) is used here, not embed_documents() (plural,
    # used in ingestion) — same underlying model, but this is the
    # single-text version meant for one-off queries rather than batches.

    # --- Step 4: retrieve the most relevant chunks -------------------------
    chunks = _retrieve_top_chunks(db, question_vector)

    if not chunks:
        # No chunks in the database at all (e.g. nothing ingested yet) —
        # short-circuit instead of sending an empty context to the LLM.
        answer = "I don't have any documents ingested yet to answer that from."
        source_chunk_ids = []
        grounded, unsupported_claims = True, ""
        # Nothing to hallucinate against an empty context - the check is
        # skipped, not run and passed, since there's no {context} to verify against.
    else:
        # --- Step 5: build the prompt and ask the LLM -----------------------
        context = _build_context(chunks)
        prompt = RAG_PROMPT.format(context=context, question=question)
        response = llm.invoke(prompt)
        answer = _extract_text(response.content)
        source_chunk_ids = [c.id for c in chunks]
        # This list is exactly what gets stored on the assistant row
        # below — it's the traceability link the Day 5 SOW's correction
        # flow depends on entirely.

        # --- Step 5.5 (Step 17): output-side groundedness check ---------------
        # Same retrieved chunks, re-used as the verification source - no
        # second retrieval, just a second LLM call checking the FIRST
        # call's own answer against what it was actually given to read.
        groundedness = check_groundedness(answer, context)
        grounded = groundedness["grounded"]
        unsupported_claims = groundedness["unsupported_claims"]

    # --- Step 6: save the assistant's row, WITH its source chunks ------
    db.add(RagAuditLog(
        session_id=session_row.id,
        turn_id=turn_id,
        user_id=user_id,
        role="assistant",
        content=answer,
        source_chunk_ids=source_chunk_ids,
        grounded=grounded,
        unsupported_claims=unsupported_claims,
    ))
    db.commit()

    # Capture the plain int NOW, while session_row is still attached to an
    # open session — db.commit() expires its attributes (so the next
    # access would re-fetch from the DB to guarantee freshness), and
    # db.close() below means that re-fetch would have nowhere to go,
    # raising DetachedInstanceError. Reading it into a plain variable
    # first sidesteps the problem entirely.
    session_id_value = session_row.id

    db.close()

    return {
        "answer": answer,
        "source_chunk_ids": source_chunk_ids,
        "session_id": session_id_value,
        "grounded": grounded,
        "unsupported_claims": unsupported_claims,
    }
