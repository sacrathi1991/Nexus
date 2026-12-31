"""
Other_Documents/Learning_Examples/checkpointer_memory_demo.py

A standalone, runnable demo of LangGraph's CHECKPOINTER mechanism - a
genuinely DIFFERENT kind of memory from the "conversation_turns" (short-
term/long-term, question+final-answer) design discussed conceptually for
Nexus. This file makes that difference concrete and visible.

2 mock tools (get_weather, get_population - deterministic, no real API),
bound to ONE agent that loops (reason -> call a tool -> observe -> reason
again -> ... -> final answer), SAME shape as v2's single-agent pattern.
Compiled WITH a checkpointer this time (MemorySaver - RAM-only, for demo
simplicity; a real deployment would use PostgresSaver/SqliteSaver for
durability across a restart - see this file's own prints for where that
distinction shows up).

TWO separate .invoke() calls are made, using the SAME thread_id - the
second question ("What about its population?") can only be resolved
because the checkpointer automatically carried the FULL internal message
history (including which city "it" refers to) forward from the first
call, with ZERO manual history-fetching code written anywhere in this
file.

The key conceptual point this demo exists to show: checkpointer memory is
NOT the same thing as the "short-term/long-term" (conversation_turns-
style) memory discussed for Nexus. Checkpointer memory is the LOW-LEVEL,
step-by-step internal working memory of the REASON -> ACT -> OBSERVE loop
itself - it is what lets the agent know "where have I gotten to so far
within reaching one final answer," potentially across MULTIPLE separate
invoke() calls. The conversation_turns design is a much more CONDENSED,
business-level record (just the final question + final answer per turn),
built BY HAND for reporting/audit purposes - a checkpointer gives you the
full raw trace automatically, but as an opaque internal blob, not a
queryable table.

This is NOT part of the Nexus app itself - it doesn't touch RAG, NL2SQL,
or graph/ at all. It exists purely to make checkpointer memory concrete
and runnable, using the same shared Gemini client (llm.llm_client)
already configured for this project, so no new API key setup is needed.

Run from the project root:
    python "Other_Documents/Learning_Examples/checkpointer_memory_demo.py"

This needs real network access to the Gemini API - it will not run inside
a sandboxed shell with no internet access; run it from your own terminal.
"""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from langchain_core.tools import tool
from langchain_core.messages import HumanMessage
from langgraph.graph import StateGraph, START, END, MessagesState
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.memory import MemorySaver

from llm.llm_client import llm
from graph.common.text_utils import extract_text


# --- 2 mock tools - deterministic, no real API, so the demo is fast and
# free to run repeatedly -------------------------------------------------
@tool
def get_weather(city: str) -> str:
    """Get the current weather for a city."""
    fake_weather = {
        "mumbai": "32C, humid, light rain expected",
        "delhi": "28C, clear skies",
    }
    return fake_weather.get(city.lower(), f"No weather data for {city}")


@tool
def get_population(city: str) -> str:
    """Get the population of a city."""
    fake_population = {
        "mumbai": "approximately 20 million (metro area)",
        "delhi": "approximately 32 million (metro area)",
    }
    return fake_population.get(city.lower(), f"No population data for {city}")


tools = [get_weather, get_population]
llm_with_tools = llm.bind_tools(tools)


def agent_node(state: MessagesState):
    response = llm_with_tools.invoke(state["messages"])
    return {"messages": [response]}


def should_continue(state: MessagesState):
    last_message = state["messages"][-1]
    if getattr(last_message, "tool_calls", None):
        return "tools"
    return END


graph = StateGraph(MessagesState)
graph.add_node("agent", agent_node)
graph.add_node("tools", ToolNode(tools))
graph.add_edge(START, "agent")
graph.add_conditional_edges("agent", should_continue, {"tools": "tools", END: END})
graph.add_edge("tools", "agent")

# THE KEY LINE this whole demo is about - compiling WITH a checkpointer.
# MemorySaver keeps every checkpoint in a plain Python dict in RAM - fine
# for this demo, but it means this history is gone the instant this
# script's process ends. A real deployment wanting fault tolerance across
# an actual restart would use PostgresSaver/SqliteSaver instead - same
# checkpointing BEHAVIOR, just a durable backend underneath it.
checkpointer = MemorySaver()
compiled_graph = graph.compile(checkpointer=checkpointer)

# The thread_id is what ties multiple SEPARATE .invoke() calls together as
# "the same conversation" - this is the ONLY thing that would normally
# change between a real user's different conversations.
config = {"configurable": {"thread_id": "demo-thread-1"}}

def ask(question: str):
    print(f"\n{'=' * 70}")
    print(f"USER: {question}")
    print('=' * 70)

    result = compiled_graph.invoke({"messages": [HumanMessage(content=question)]}, config=config)

    for msg in result["messages"]:
        tool_calls = getattr(msg, "tool_calls", None)
        if tool_calls:
            for tc in tool_calls:
                print(f"  -> calling {tc['name']}({tc['args']})")
        elif getattr(msg, "type", None) == "tool":
            print(f"  <- tool result: {msg.content}")

    final_answer = extract_text(result["messages"][-1].content)
    print(f"\nFINAL ANSWER: {final_answer}")

    # --- Inspect what the checkpointer actually saved -----------------------
    # get_state() returns the LATEST checkpoint for this thread_id - the
    # full current state, not a condensed summary. Printing the raw
    # message count here makes "the checkpointer kept growing the whole
    # internal history" visible, rather than theoretical.
    snapshot = compiled_graph.get_state(config)
    print(f"\n[CHECKPOINT] total messages now held in this thread's saved state: {len(snapshot.values['messages'])}")
    print(f"[CHECKPOINT] this snapshot's own checkpoint_id: {snapshot.config['configurable']['checkpoint_id']}")


print("Checkpointer memory demo - 2 questions, SAME thread_id, no manual history code written anywhere.\n")

# Question 1 - establishes "Mumbai" in the checkpointed message history.
ask("What's the weather in Mumbai?")

# Question 2 - a genuine follow-up. "its" can ONLY resolve to "Mumbai"
# because the checkpointer automatically carried Question 1's full
# message history forward into this SEPARATE .invoke() call - nothing in
# THIS function call mentions Mumbai directly.
ask("What about its population?")

# --- Show the full checkpoint HISTORY for this thread, not just the latest --
print(f"\n{'=' * 70}")
print("Full checkpoint history for thread 'demo-thread-1' (every super-step saved):")
print('=' * 70)
history = list(compiled_graph.get_state_history(config))
print(f"Total checkpoints saved across both questions: {len(history)}")
for i, snap in enumerate(reversed(history)):
    msg_count = len(snap.values.get("messages", []))
    print(f"  checkpoint #{i}: checkpoint_id={snap.config['configurable']['checkpoint_id'][:8]}... | messages so far: {msg_count}")

print(
    "\nNotice: this entire growing message history (including which tool "
    "was called, with what arguments, and what it returned) was available "
    "to the SECOND question automatically - this is checkpointer memory: "
    "the low-level, step-by-step internal trace of the reasoning loop "
    "itself, not a condensed 'question + final answer' summary like "
    "Nexus's own conversation_turns design."
)
