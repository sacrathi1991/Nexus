"""
graph/v3_multi_agent/build_multi_agent_graph.py

WHY THIS VERSION (v3) EXISTS: v2 (graph/v2_single_agent) already fixes v1's
"can only call one tool" limitation - it can call both rag_tool and
nl2sql_tool for one compound question. v3 exists to demonstrate a
DIFFERENT axis of change, not a further capability fix: instead of ONE
LLM reasoning about both raw tools directly, EACH tool gets wrapped in
its OWN independent agent (its own LLM, its own compiled graph, its own
internal reasoning loop), and a SUPERVISOR agent coordinates between
them - the supervisor never sees rag_tool/nl2sql_tool directly, only the
2 wrapped sub-agents.

This is exactly Part 2's pattern from Other_Documents/Learning_Examples/
single_vs_multi_agent_demo.py (multi-agent: N single-tool sub-agents +
1 supervisor), applied to Nexus's 2 real tools instead of mock ones.

For today's 2 simple tools, v2 and v3 will often produce near-identical
answers - the real value of v3 shows up as tools/sub-agents grow more
complex or numerous, where each sub-agent can have its OWN specialized
reasoning (e.g. a future sub-agent that itself uses multiple raw tools)
without the top-level supervisor needing to understand any of that detail.

Called from: run_chat_v3.py
"""

import re

from langchain_core.tools import tool, StructuredTool
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langgraph.graph import StateGraph, START, END, MessagesState
from langgraph.prebuilt import ToolNode

from graph.common.text_utils import extract_text
from graph.common.response_cache import get_cached_response, set_cached_response
from graph.common.semantic_cache import get_semantically_cached_response, set_semantically_cached_response
from graph.common.mcp_tools import get_tavily_tools
from graph.common.input_guardrail import check_input_guardrail
from graph.common.conversation_memory import (
    get_or_create_session,
    create_pending_turn,
    complete_turn,
    record_immediate_turn,
    get_recent_turns,
    log_tavily_call,
)

from llm.llm_client import llm
from graph.common.agent_tools import make_rag_tool, make_nl2sql_tool


SUPERVISOR_SYSTEM_PROMPT = (
    "Before calling any tool, briefly state in one short sentence which "
    "tool you are choosing and why it fits what the question needs right "
    "now. If the question has multiple parts, name the plan for covering "
    "all of them before your first tool call, then address one part at a "
    "time. This explanation is for a human watching your reasoning live - "
    "always include it, even when the right tool seems obvious."
)
# WHY THIS EXISTS: without it, Gemini's tool-calling responses contain
# ONLY the function call itself - no accompanying text - so a human
# watching the terminal sees "-> calling tavily_search(...)" with zero
# visibility into WHY that tool, out of everyone available, was picked.
# This is a visibility-only prompt addition - it does not change WHICH
# tool gets called, only whether the model also narrates its own choice
# alongside making it. _stream_and_report() prints this text (see its
# "reasoning:" line) whenever the model includes it.


def _emit(on_progress, message: str) -> None:
    """Frontend build (Day 17/18) - every existing print() call site below
    is replaced with this, so terminal visibility stays EXACTLY as it was
    (print still always happens) while ALSO routing the same text to
    on_progress, an optional callback the FastAPI streaming endpoint
    (/ask/stream) uses to forward live progress to the browser. on_progress
    is None for v1/v2/CLI and any direct call that doesn't pass one -
    print() is the only thing that happens then, unchanged from before.
    """
    print(message)
    if on_progress:
        on_progress(message)


_URL_PATTERN = re.compile(r"https?://\S+")


def _extract_urls(text: str, limit: int = 5) -> list[str]:
    """Frontend build (Day 17/18) - citations for Tavily answers. Tavily's
    MCP tools return plain text (not structured JSON), but that text
    already contains "URL: https://..." lines (visible in this file's own
    terminal output) - a simple regex is enough to pull real source links
    out of it, deduplicated, in first-seen order, capped at `limit` so one
    huge search result doesn't produce an unreadable citation list."""
    if not text:
        return []
    seen = []
    for url in _URL_PATTERN.findall(text):
        url = url.rstrip(").,;")  # trailing punctuation the regex can't help grabbing
        if url not in seen:
            seen.append(url)
        if len(seen) >= limit:
            break
    return seen


def _make_one_tool_agent(bound_tool):
    """Builds and compiles ONE single-tool sub-agent - its own LLM, its
    own agent<->tools loop, bound to only ONE tool. This sub-agent has no
    knowledge that any other tool or sub-agent exists; it is fully
    independent and could be invoked entirely on its own.

    Same shape as v2's build_agent_graph(), just with a list of exactly
    1 tool instead of 2 - this is deliberate: it's the same mechanical
    pattern, applied at a smaller scope, that gets nested one level deeper
    for the multi-agent version below.
    """
    llm_with_one_tool = llm.bind_tools([bound_tool])

    def agent_node(state: MessagesState):
        response = llm_with_one_tool.invoke(state["messages"])
        return {"messages": [response]}

    def should_continue(state: MessagesState):
        last_message = state["messages"][-1]
        if getattr(last_message, "tool_calls", None):
            return "tools"
        return END

    graph = StateGraph(MessagesState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", ToolNode([bound_tool]))
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", should_continue, {"tools": "tools", END: END})
    graph.add_edge("tools", "agent")

    return graph.compile()  # graph.compile() #1 or #2 - one per sub-agent


def _stream_and_report(compiled_graph, label: str, initial_messages: list, on_progress=None) -> dict:
    """Runs a compiled graph using .stream() instead of .invoke(), printing
    a live progress line for every step as it happens - which tool is
    being called (and with what argument), and a preview of what came
    back - instead of staying silent until the whole chain finishes.

    This is purely a VISIBILITY layer: it changes nothing about what the
    graph computes, only how much of its progress is visible while it
    runs. Used for BOTH the supervisor's own loop and each sub-agent's
    internal loop (with a different "label" per level), so nested
    reasoning is visible at every level, not just the top one.

    stream_mode="values" means each yielded item is the FULL current
    state (the growing messages list), so the last message at each step
    is always the newest thing that just happened - no manual diffing
    needed to figure out what's new.
    """
    final_state = {"messages": initial_messages}
    for state in compiled_graph.stream({"messages": initial_messages}, stream_mode="values"):
        final_state = state
        last_message = state["messages"][-1]

        tool_calls = getattr(last_message, "tool_calls", None)
        if tool_calls:
            # The model's own explanation for THIS choice, if it produced
            # one - Gemini can emit plain text alongside a tool call, not
            # just the call itself, but only does so reliably when asked
            # to (see SUPERVISOR_SYSTEM_PROMPT below). Printed before the
            # call itself so a reader sees "why" before "what".
            reasoning_text = extract_text(last_message.content) if last_message.content else ""
            if reasoning_text:
                _emit(on_progress, f"  [{label}] reasoning: {reasoning_text}")
            for tc in tool_calls:
                _emit(on_progress, f"  [{label}] -> calling {tc['name']}({tc['args']})")
        elif getattr(last_message, "type", None) == "tool":
            preview = extract_text(last_message.content)
            preview = preview[:150] + ("..." if len(preview) > 150 else "")
            _emit(on_progress, f"  [{label}] <- result: {preview}")
        elif getattr(last_message, "type", None) == "ai":
            _emit(on_progress, f"  [{label}] done reasoning.")

    return final_state


def _run_subagent_and_get_final_text(compiled_subagent, label: str, subtask: str, on_progress=None) -> str:
    """Runs a compiled sub-agent to completion on one subtask (streaming
    its own internal progress under the given label), returning only its
    final text answer. The SUPERVISOR never sees how many times the
    sub-agent called its own tool - only this final text crosses back up
    to it - but the TERMINAL (and now, optionally, the browser - Day
    17/18's on_progress) shows it, via _stream_and_report's _emit calls,
    so a human watching isn't left in the dark.
    """
    _emit(on_progress, f"  [{label}] starting on subtask: {subtask!r}")
    result = _stream_and_report(compiled_subagent, label, [HumanMessage(content=subtask)], on_progress=on_progress)
    return extract_text(result["messages"][-1].content)


def _wrap_tavily_tool_with_audit_log(
    bound_tool, turn_id: int, session_id: int, user_id: int | None,
    source_log: list = None, on_progress=None,
):
    """Wraps one already-sync-compatible Tavily tool (from mcp_tools.py)
    with a THIN audit-logging layer - calls the real tool exactly as
    before, then persists one tavily_audit_log row (Day 15/16, closing
    the gap where no Tavily call was ever recorded anywhere, cache hit or
    miss). Wrapped fresh per QUESTION (here, inside build_multi_agent_graph,
    which runs once per full-pipeline call) even though the underlying
    tools themselves are cached at module level in mcp_tools.py - this is
    the cheap part (just capturing turn_id/session_id/user_id via
    closure), not the expensive MCP discovery handshake.

    source_log (Day 17/18, optional): same pattern as make_rag_tool/
    make_nl2sql_tool's source_log - a mutable list this APPENDS to with
    {"subtask": ..., "urls": [...]}, extracted from the tool's own
    (unstructured) text result via _extract_urls(). This is what makes a
    Tavily-sourced answer citable in the frontend the same way RAG
    (source filenames) and NL2SQL (the actual SQL) already are.
    """

    def audited_func(**kwargs):
        # No "-> calling" _emit here - _stream_and_report's own loop
        # already prints that line for every supervisor tool call,
        # Tavily's included (it's bound directly to the supervisor, not
        # wrapped in a sub-agent) - this would just duplicate it.
        result = bound_tool.invoke(kwargs)
        result_text = extract_text(result) if not isinstance(result, str) else result
        log_tavily_call(
            turn_id=turn_id,
            session_id=session_id,
            user_id=user_id,
            subtask=str(kwargs),
            tool_called=bound_tool.name,
            query_sent=str(kwargs),
            result_summary=result_text[:500] if result_text else None,
        )
        if source_log is not None:
            source_log.append({"subtask": str(kwargs), "urls": _extract_urls(result_text)})
        return result

    return StructuredTool(
        name=bound_tool.name,
        description=bound_tool.description,
        args_schema=bound_tool.args_schema,
        func=audited_func,
    )


def build_multi_agent_graph(
    user_context: dict = None, turn_id: int = None, session_id: int = None, user_id: int = None,
    on_progress=None,
):
    """Builds the full multi-agent hierarchy for one conversation:
    2 independent sub-agents (Step A), each wrapped as a plain tool the
    supervisor can call (Step B), and one supervisor bound to those
    wrapped tools (Step C).

    turn_id/session_id/user_id (Day 15/16, optional): when given (the
    normal case now - ask_nexus_multiagent() always resolves these before
    calling this), threaded down into every tool so its own audit row
    (rag_audit_log / nl2sql_audit_log / tavily_audit_log) links back to
    the parent conversation_turns row. None only disables the DB writes,
    not the tools themselves - kept optional so this function still works
    if ever called standalone (e.g. a future eval harness tweak).

    Returns (compiled_supervisor_graph, session_holder, nl2sql_source_log,
    rag_source_log, tavily_source_log) - session_holder is the same
    session_id-tracking mechanism as v2 (now pre-seeded with the
    ALREADY-resolved session_id, so ask()'s own "create if none" fallback
    never actually triggers for v3 anymore), nl2sql_source_log is a
    mutable list nl2sql_tool appends to every time it runs (semantic-layer
    vs freeform, plus the raw rows - Day 17/18's chart option), and
    rag_source_log is the same pattern for Step 17's groundedness verdict
    (plus Day 17/18's resolved source filenames) - see make_rag_tool()/
    make_nl2sql_tool()'s docstrings in agent_tools.py. tavily_source_log
    (Day 17/18, new) is the same pattern for Tavily's own citations - the
    URLs extracted from each call's result text.

    on_progress (Day 17/18, optional): forwarded into every _emit() call
    site below - see _emit()'s own docstring. None means "print only",
    unchanged from before this existed.
    """
    session_holder = {"session_id": session_id}
    nl2sql_source_log = []
    rag_source_log = []
    tavily_source_log = []

    # --- Step A: 2 separately-compiled, single-tool sub-agents ------------
    rag_tool = make_rag_tool(session_holder, rag_source_log, turn_id=turn_id, user_id=user_id)
    nl2sql_tool = make_nl2sql_tool(user_context, nl2sql_source_log, turn_id=turn_id, user_id=user_id)

    rag_agent = _make_one_tool_agent(rag_tool)
    nl2sql_agent = _make_one_tool_agent(nl2sql_tool)

    # --- Step B: wrap each compiled sub-agent as a plain tool --------------
    # This is "agent-as-a-tool" - the supervisor calls these exactly like
    # it would call rag_tool/nl2sql_tool directly, but each one is secretly
    # a full agent with its own internal reasoning loop.
    @tool
    def rag_agent_tool(subtask: str) -> str:
        """Delegate to the RAG agent - it can answer questions from
        ingested financial documents (earnings reports, investor
        presentations - e.g. TCS, Sherwin-Williams)."""
        _emit(on_progress, "[Supervisor] delegating to RAG agent...")
        return _run_subagent_and_get_final_text(rag_agent, "RAG Agent", subtask, on_progress=on_progress)

    @tool
    def nl2sql_agent_tool(subtask: str) -> str:
        """Delegate to the NL2SQL agent - it can answer questions from the
        Northwind business database (orders, customers, products,
        employees, suppliers)."""
        _emit(on_progress, "[Supervisor] delegating to NL2SQL agent...")
        return _run_subagent_and_get_final_text(nl2sql_agent, "NL2SQL Agent", subtask, on_progress=on_progress)

    # --- Step D (Step 15): Tavily's 4 MCP tools, added DIRECTLY - no
    # sub-agent wrapping, unlike rag_agent_tool/nl2sql_agent_tool above.
    # Each Tavily operation (search/extract/map/crawl) is a single,
    # one-shot call with no benefit from its own reasoning loop, so these
    # are bound to the supervisor exactly like a plain tool would be -
    # see mcp_tools.py's docstring for the full reasoning.
    tavily_tools = get_tavily_tools()
    _emit(on_progress, f"[Supervisor] MCP tools discovered from Tavily: {[t.name for t in tavily_tools]}")

    # Wrapped fresh here, per question, with THIS question's turn_id -
    # the underlying tools stay cached at module level (mcp_tools.py),
    # only this thin audit-logging layer is rebuilt each time.
    audited_tavily_tools = [
        _wrap_tavily_tool_with_audit_log(
            t, turn_id, session_id, user_id, source_log=tavily_source_log, on_progress=on_progress,
        )
        for t in tavily_tools
    ]

    supervisor_tools = [rag_agent_tool, nl2sql_agent_tool, *audited_tavily_tools]
    # The FULL roster the supervisor is choosing from, printed once up
    # front - not just the Tavily subset - so a human sees everything
    # available BEFORE any reasoning/tool-picking happens, not after.
    _emit(on_progress, f"[Supervisor] Full tool roster: {[t.name for t in supervisor_tools]}")

    # --- Step C: the supervisor - SAME loop shape as v2's agent, bound to
    # SUB-AGENTS + raw MCP tools together ------------------------------------
    supervisor_llm = llm.bind_tools(supervisor_tools)

    def supervisor_node(state: MessagesState):
        # The system prompt is prepended fresh on every invocation rather
        # than stored in graph state - this node only ever RETURNS the AI
        # response (see below), never the system message itself, so
        # nothing would persist it into state across turns anyway. This
        # is the standard LangGraph pattern for a node-level system
        # prompt: cheap to re-send, and guarantees it's always present
        # regardless of how many reasoning steps this question takes.
        messages = [SystemMessage(content=SUPERVISOR_SYSTEM_PROMPT)] + state["messages"]
        response = supervisor_llm.invoke(messages)
        return {"messages": [response]}

    def supervisor_should_continue(state: MessagesState):
        last_message = state["messages"][-1]
        if getattr(last_message, "tool_calls", None):
            return "tools"
        return END

    graph = StateGraph(MessagesState)
    graph.add_node("supervisor", supervisor_node)
    graph.add_node("tools", ToolNode(supervisor_tools))
    graph.add_edge(START, "supervisor")
    graph.add_conditional_edges("supervisor", supervisor_should_continue, {"tools": "tools", END: END})
    graph.add_edge("tools", "supervisor")

    compiled_supervisor = graph.compile()  # graph.compile() #3 - the top-level supervisor
    # Total for this version: 3 separate graph.compile() calls
    # (2 sub-agents + 1 supervisor), versus v2's single graph.compile().

    return compiled_supervisor, session_holder, nl2sql_source_log, rag_source_log, tavily_source_log


def ask_nexus_multiagent(
    question: str, session_id: int = None, user_context: dict = None, user_id: int = None,
    on_progress=None,
) -> dict:
    """The single entry point. Order of operations, Day 15/16's design:
        -1. Resolve a real session_id (conversation_memory.py's
            get_or_create_session()) - UNCONDITIONALLY, before anything
            else, independent of which tool ends up answering. Fixes a
            real, confirmed gap: session creation used to depend entirely
            on the RAG agent running, so an NL2SQL-only or Tavily-only
            first question never got a session_id at all.
        0. Input guardrail (input_guardrail.py) - jailbreak attempt or
           out-of-scope request? Blocked here costs one small LLM call
           and nothing else - no cache lookup, no Tavily/DB/embedding
           calls ever happen for a question that gets blocked. Still
           recorded as a conversation_turns row (blocked_by_guardrail=True)
           - this is what makes even a blocked question visible at all.
        1. Exact-match cache (response_cache.py) - same question, worded
           identically. Free to check, zero API cost.
        2. Semantic cache (semantic_cache.py) - same question, worded
           differently. Costs one embedding call to check, catches
           paraphrases the exact-match tier can't.
    Only on a miss from BOTH cache tiers does the full pipeline run -
    which now ALSO feeds the last SHORT_TERM_MEMORY_TURNS completed turns
    for this session back to the supervisor as prior conversation context
    (conversation_memory.py's get_recent_turns()), replacing RAG's own
    retired _get_recent_history() - one mechanism covering RAG/NL2SQL/
    Tavily turns alike, not a RAG-only 2-message window.

    Returns:
        {"answer": str, "sub_agents_called": list[str],
         "session_id": int | None, "from_cache": bool,
         "cache_type": "exact" | "semantic" | None,
         "blocked_by_guardrail": bool}

    from_cache/cache_type are the explicit, always-present signal for
    whether (and HOW) this answer came from Redis instead of a full
    pipeline run - never left implicit, so a caller (or a human reading
    CLI output) can always tell what happened without guessing from
    latency alone.

    sub_agents_called lists which sub-agent(s) the SUPERVISOR chose to
    delegate to, in order - notice this can only ever contain
    "rag_agent_tool" / "nl2sql_agent_tool", never "rag_tool"/"nl2sql_tool"
    directly, since the supervisor has no visibility into the raw tools at
    all - that isolation is the defining feature of this version.

    Known, deliberately-accepted limitation: both Redis cache tiers are
    STILL per-question, not conversation-aware - a cached answer can come
    from a completely different, unrelated conversation if the same (or
    similar) question was ever asked before. The short-term memory feed
    above does NOT change this - it only affects the full-pipeline path,
    not whether a cache hit can fire. Documented as a real tradeoff of
    keeping the cache layer simple (Day 15, Section 6).
    """
    # Day 17/18 (feedback pass) - wraps whatever on_progress the caller gave
    # (None, for the API's plain /ask; the live-streaming callback, for
    # /ask/stream) so every _emit() below ALSO accumulates into this list,
    # regardless of which caller is listening live. This is what gets
    # persisted via complete_turn()'s extras - a reloaded historical turn
    # can then show the exact same step-by-step trace a live one showed.
    collected_progress: list[str] = []

    def _tracked_on_progress(message: str) -> None:
        collected_progress.append(message)
        if on_progress:
            on_progress(message)

    session_id = get_or_create_session(session_id, user_id)

    # Fetched BEFORE the guardrail check (Day 16 fix, confirmed via a real
    # bug report) - without this, the guardrail judged a genuine follow-up
    # ("where is the headquarter of THIS COMPANY") in total isolation,
    # with no idea a prior turn had just established which company -
    # exactly the kind of question short-term memory exists to make
    # answerable, being blocked before memory ever got a chance to help.
    recent_turns = get_recent_turns(session_id)

    guardrail = check_input_guardrail(question, recent_turns=recent_turns)
    _emit(
        _tracked_on_progress,
        f"[Guardrail] jailbreak_attempt={guardrail['jailbreak_attempt']} "
        f"in_scope={guardrail['in_scope']} - {guardrail['reason']}"
    )
    if not guardrail["allowed"]:
        answer = f"I can't help with that. {guardrail['reason']}"
        record_immediate_turn(session_id, user_id, question, answer, blocked_by_guardrail=True)
        return {
            "answer": answer,
            "sub_agents_called": [],
            "nl2sql_source_log": [],
            "rag_source_log": [],
            "tavily_source_log": [],
            "session_id": session_id,
            "from_cache": False,
            "cache_type": None,
            "blocked_by_guardrail": True,
        }

    exact_hit = get_cached_response(question, user_context)
    if exact_hit is not None:
        record_immediate_turn(
            session_id, user_id, question, exact_hit["answer"], from_cache=True, cache_type="exact",
            extras={
                "nl2sql_source_log": exact_hit.get("nl2sql_source_log", []),
                "rag_source_log": exact_hit.get("rag_source_log", []),
                "tavily_source_log": exact_hit.get("tavily_source_log", []),
                "progress_log": [],  # nothing ran this time - this IS the full "trace" for a cache hit
            },
        )
        return {
            "answer": exact_hit["answer"],
            "sub_agents_called": exact_hit["sub_agents_called"],
            "nl2sql_source_log": exact_hit.get("nl2sql_source_log", []),
            "rag_source_log": exact_hit.get("rag_source_log", []),
            "tavily_source_log": exact_hit.get("tavily_source_log", []),
            "session_id": session_id,
            "from_cache": True,
            "cache_type": "exact",
            "blocked_by_guardrail": False,
        }

    semantic_hit = get_semantically_cached_response(question, user_context)
    if semantic_hit is not None:
        record_immediate_turn(
            session_id, user_id, question, semantic_hit["answer"], from_cache=True, cache_type="semantic",
            extras={
                "nl2sql_source_log": semantic_hit.get("nl2sql_source_log", []),
                "rag_source_log": semantic_hit.get("rag_source_log", []),
                "tavily_source_log": semantic_hit.get("tavily_source_log", []),
                "progress_log": [],
            },
        )
        return {
            "answer": semantic_hit["answer"],
            "sub_agents_called": semantic_hit["sub_agents_called"],
            "nl2sql_source_log": semantic_hit.get("nl2sql_source_log", []),
            "rag_source_log": semantic_hit.get("rag_source_log", []),
            "tavily_source_log": semantic_hit.get("tavily_source_log", []),
            "session_id": session_id,
            "from_cache": True,
            "cache_type": "semantic",
            "matched_question": semantic_hit["matched_question"],
            "similarity_score": semantic_hit["similarity_score"],
            "blocked_by_guardrail": False,
        }

    # --- Full pipeline: recent_turns was already fetched above (and now
    # also used for the guardrail check) - re-used here as-is, BEFORE this
    # turn exists, so the new question never shows up in its own "recent
    # history". Create the pending turn now to get a real turn_id to hand down.
    turn_id = create_pending_turn(session_id, user_id, question)
    _emit(_tracked_on_progress, f"[Supervisor] short-term memory: feeding {len(recent_turns)} prior turn(s) from this session")

    initial_messages = []
    for turn in recent_turns:
        initial_messages.append(HumanMessage(content=turn["question"]))
        initial_messages.append(AIMessage(content=turn["answer"]))
    initial_messages.append(HumanMessage(content=question))

    compiled_supervisor, session_holder, nl2sql_source_log, rag_source_log, tavily_source_log = build_multi_agent_graph(
        user_context, turn_id=turn_id, session_id=session_id, user_id=user_id, on_progress=_tracked_on_progress,
    )

    _emit(_tracked_on_progress, "[Supervisor] starting...")
    result = _stream_and_report(compiled_supervisor, "Supervisor", initial_messages, on_progress=_tracked_on_progress)

    sub_agents_called = [
        tc["name"]
        for m in result["messages"]
        for tc in (getattr(m, "tool_calls", None) or [])
    ]

    final_answer = extract_text(result["messages"][-1].content)
    complete_turn(turn_id, final_answer, extras={
        "nl2sql_source_log": nl2sql_source_log,
        "rag_source_log": rag_source_log,
        "tavily_source_log": tavily_source_log,
        "progress_log": collected_progress,
    })

    response = {
        "answer": final_answer,
        "sub_agents_called": sub_agents_called,
        "nl2sql_source_log": nl2sql_source_log,
        "rag_source_log": rag_source_log,
        "tavily_source_log": tavily_source_log,
        "session_id": session_holder["session_id"],
        "from_cache": False,
        "cache_type": None,
        "blocked_by_guardrail": False,
    }

    # Only answer + sub_agents_called + nl2sql_source_log + rag_source_log +
    # tavily_source_log are cached - session_id is specific to THIS
    # conversation and must never leak into a future cache hit for a
    # different caller. Stored in BOTH tiers, so either a later exact
    # repeat or a later paraphrase of this SAME question can hit on the
    # next ask - citations included, since a cache hit should be just as
    # citable as a fresh answer.
    cacheable_result = {
        "answer": response["answer"],
        "sub_agents_called": response["sub_agents_called"],
        "nl2sql_source_log": response["nl2sql_source_log"],
        "rag_source_log": response["rag_source_log"],
        "tavily_source_log": response["tavily_source_log"],
    }
    set_cached_response(question, user_context, cacheable_result)
    set_semantically_cached_response(question, user_context, cacheable_result)

    return response
