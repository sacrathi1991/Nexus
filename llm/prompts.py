"""
llm/prompts.py

The prompt template that turns (retrieved chunks + user's question) into
the actual text sent to the LLM. Kept in its own file, separate from
query_service.py, so the wording of the prompt can be tuned without
touching any retrieval/database logic — same "one concern per file" idea
as everything else in this project.

Called from: services/query_service.py, as:
    prompt = RAG_PROMPT.format(context=context_text, question=question)
"""

from langchain_core.prompts import PromptTemplate

RAG_PROMPT = PromptTemplate.from_template(
    """You are Nexus, an assistant answering questions using ONLY the context provided below.
If the answer isn't contained in the context, say you don't have enough information — do not guess or use outside knowledge.

Context:
{context}

Question:
{question}

Answer:"""
)
# PromptTemplate.from_template() parses the {context} and {question}
# placeholders out of this string. Later, .format(context=..., question=...)
# fills them in and returns a plain string ready to hand to the LLM.
#
# Retired (Day 15/16): this template used to also take a {history} slot,
# fed by query_service.py's own hand-built _get_recent_history() (last 2
# raw messages, RAG-only). That mechanism is now RETIRED in favor of one
# conversation-wide short-term memory feed, built once at the supervisor
# level (graph/common/conversation_memory.py's get_recent_turns(),
# covering RAG/NL2SQL/Tavily turns alike) rather than duplicated here for
# RAG alone — see Day 16's "double-feeding" gotcha for why running both
# would have been wasteful. The instruction "using ONLY the context
# provided" still means the retrieved CHUNKS are the sole source of
# facts for THIS call — any conversational context the supervisor
# prepended arrives as separate prior messages, never folded into this
# prompt's own {context} slot.


GROUNDEDNESS_PROMPT = PromptTemplate.from_template(
    """You are a fact-checker verifying whether an AI-generated answer is fully supported by its source material.

Source material (the ONLY thing the answer is allowed to be based on):
{context}

Generated answer to verify:
{answer}

Check whether every factual claim in the answer - every number, name, date, or specific detail - actually appears in or is directly implied by the source material above. An answer is NOT grounded if it states a specific fact that does not appear in the source material, even if it sounds plausible or is the kind of thing that COULD be true.

Respond with ONLY valid JSON, no other text, in this exact shape:
{{"grounded": true|false, "unsupported_claims": "<describe any claims not backed by the source, or empty string if fully grounded>"}}"""
)
# Step 17 - the output-side groundedness guardrail (RAG only - NL2SQL's
# answers are generated from actual live query RESULTS, not a document an
# LLM might misread, which is already a stronger form of groundedness by
# construction). Called from services/groundedness_check.py, AFTER an
# answer is generated, using the SAME retrieved chunks as {context} - this
# is a second, independent LLM call whose only job is to catch the
# generation step hallucinating something the source material never said.
