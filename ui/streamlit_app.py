"""
ui/streamlit_app.py

Frontend build (Day 17/18), Phases 1-3 - the login-gated, ChatGPT/Claude-
style chat screen. Talks ONLY to api/main.py over HTTP (via `requests`),
never by importing graph/services modules directly - Streamlit and
FastAPI are two separate processes, exactly as they'll be on AWS later.

Per-session document upload is deliberately NOT here - see Day 15 -
Frontend Build Plan.docx's "Deferred" section (waits for real S3 access).

Chart option (per-question, not per-session): appears only next to an
answer that just came from NL2SQL with chart-worthy rows (2+ rows, at
least one numeric column). Rendered directly in a right-hand column
alongside the answer (no popover - a popover's own fixed width clipped
against the page edge, needing an internal scrollbar to see the whole
chart; a column has no such limit and needs no click to reveal). Built
with matplotlib + seaborn (seaborn only changes the STYLE - theme,
palette, gridlines, value labels - matplotlib still does the actual
drawing and PNG export; seaborn has no chart type this bar chart needs
that plain matplotlib couldn't already do). Only works for a question
asked in THIS browser session - nl2sql_audit_log only ever stored
row_count, never the actual rows, so a question reloaded from a past
session's history (_load_session) has no rows to chart. A real
limitation, not hidden: a chart-worthy historical turn simply shows no
chart at all, rather than a broken one.

Reasoning trail (same pass): a "🧠 Reasoning trail" dropdown under each
answer - a readable summary (cache hit/miss, NL2SQL semantic-layer-vs-
generated-SQL, RAG groundedness - the same formatting run_chat_v3.py's
OWN CLI prints after getting a result, never previously reachable
through the API) plus the full raw step-by-step trace (every line
/ask/stream already streamed live, now also kept instead of discarded
once the "Thinking..." box collapses). Same session-only limitation as
chart/citations above - nothing here is persisted to the database yet.

Run (with api/main.py already running separately):
    streamlit run ui/streamlit_app.py
"""

import io
import json

import matplotlib
matplotlib.use("Agg")  # headless - never tries to open a GUI window, needed in a server process
import matplotlib.pyplot as plt
import pandas as pd
import requests
import seaborn as sns
import streamlit as st

API_BASE_URL = "http://127.0.0.1:8000"

st.set_page_config(page_title="Nexus", page_icon="💬", layout="wide")

sns.set_theme(style="whitegrid")  # grid lines, cleaner default font/spacing than raw matplotlib


# --- Session state scaffolding ----------------------------------------------
def _init_state():
    defaults = {
        "token": None, "user_id": None, "email": None, "role": None,
        "session_id": None,
        # [{"role": "user"/"assistant", "content": str, "chart_rows": list[dict] | None}]
        "messages": [],
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _auth_headers():
    return {"Authorization": f"Bearer {st.session_state.token}"}


def _logout():
    for key in ("token", "user_id", "email", "role", "session_id", "messages"):
        st.session_state[key] = None if key != "messages" else []
    st.rerun()


_init_state()


# --- Login screen -----------------------------------------------------------
def render_login():
    st.title("Nexus")
    st.caption("Log in to continue")

    with st.form("login_form"):
        email = st.text_input("Email")
        password = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Log in")

    if submitted:
        try:
            resp = requests.post(
                f"{API_BASE_URL}/login",
                json={"email": email, "password": password},
                timeout=10,
            )
        except requests.exceptions.ConnectionError:
            st.error(f"Can't reach the Nexus API at {API_BASE_URL}. Is `uvicorn api.main:app` running?")
            return

        if resp.status_code == 200:
            data = resp.json()
            st.session_state.token = data["token"]
            st.session_state.user_id = data["user_id"]
            st.session_state.email = data["email"]
            st.session_state.role = data["role"]
            st.rerun()
        else:
            st.error(resp.json().get("detail", "Login failed."))


# --- Chart helpers ------------------------------------------------------------
def _is_chart_worthy(rows: list[dict] | None) -> bool:
    """2+ rows (a single aggregate number has nothing to compare across)
    and at least one numeric column to actually plot."""
    if not rows or len(rows) < 2:
        return False
    return any(isinstance(v, (int, float)) and not isinstance(v, bool) for v in rows[0].values())


def _render_chart_png(rows: list[dict]) -> bytes | None:
    """matplotlib does the actual drawing and PNG export (seaborn has no
    rendering engine of its own - it's a styling layer ON TOP of
    matplotlib); sns.set_theme() above sets the grid/font/spacing once
    for every chart, and sns.barplot() here replaces a plain ax.bar()
    call to get a cleaner default color palette and consistent styling
    with almost no extra code."""
    df = pd.DataFrame(rows)
    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    label_cols = [c for c in df.columns if c not in numeric_cols]
    if not numeric_cols or not label_cols:
        return None

    label_col, value_col = label_cols[0], numeric_cols[0]
    df = df.sort_values(value_col, ascending=False)

    fig, ax = plt.subplots(figsize=(6, 4.5))
    sns.barplot(x=df[label_col].astype(str), y=df[value_col], hue=df[label_col].astype(str),
                palette="viridis", legend=False, ax=ax)
    ax.set_xlabel("")
    ax.set_ylabel(value_col.replace("_", " ").title())
    ax.set_title(f"{value_col.replace('_', ' ').title()} by {label_col.replace('_', ' ').title()}", fontsize=12)
    # hue= (above) gives each bar its own container (one bar per hue
    # group) rather than one container holding all of them - label EVERY
    # container, not just containers[0], or only the first bar gets a label.
    for container in ax.containers:
        ax.bar_label(container, fmt=lambda v: f"{v:,.0f}", padding=2, fontsize=9)
    plt.xticks(rotation=35, ha="right")
    sns.despine(left=True)
    fig.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150)
    plt.close(fig)
    buf.seek(0)
    return buf.getvalue()


def _extract_chart_rows(nl2sql_source_log: list) -> list[dict] | None:
    """A compound question can call NL2SQL more than once - this takes
    the first chart-worthy result, simplest reasonable choice for now."""
    for entry in nl2sql_source_log or []:
        rows = entry.get("rows")
        if rows and _is_chart_worthy(rows):
            return rows
    return None




# --- Sidebar: account (tucked away) + sessions list + new session -----------
def render_sidebar():
    with st.sidebar:
        with st.popover("⚙️ Account"):
            st.markdown(f"**{st.session_state.email}**")
            st.caption(f"Role: {st.session_state.role}")
            if st.button("Log out", use_container_width=True):
                _logout()

        st.divider()

        if st.button("+ New session", use_container_width=True, type="primary"):
            st.session_state.session_id = None
            st.session_state.messages = []
            st.rerun()

        st.divider()
        st.caption("Conversations")

        try:
            resp = requests.get(f"{API_BASE_URL}/sessions", headers=_auth_headers(), timeout=10)
        except requests.exceptions.ConnectionError:
            st.error("Can't reach the Nexus API.")
            return

        if resp.status_code != 200:
            st.error("Couldn't load sessions.")
            return

        for session in resp.json():
            label = session["title"] or f"Session {session['id']}"
            is_current = session["id"] == st.session_state.session_id
            if st.button(label, key=f"session_{session['id']}", use_container_width=True,
                         type="secondary" if not is_current else "primary"):
                _load_session(session["id"])
                st.rerun()


def _load_session(session_id: int):
    resp = requests.get(f"{API_BASE_URL}/sessions/{session_id}/turns", headers=_auth_headers(), timeout=10)
    if resp.status_code != 200:
        st.error("Couldn't load that conversation.")
        return
    st.session_state.session_id = session_id
    st.session_state.messages = []
    for turn in resp.json():
        st.session_state.messages.append({
            "role": "user", "content": turn["question"], "chart_rows": None, "citations": None, "caption": None,
        })
        if turn["answer"]:
            # No chart_rows/citations here on purpose - a reloaded
            # historical turn never has the underlying rows/source logs
            # available (see module docstring).
            st.session_state.messages.append({
                "role": "assistant", "content": turn["answer"], "chart_rows": None,
                "citations": None, "caption": None, "reasoning_trail": None,
            })


# --- Citations ----------------------------------------------------------------
def _build_citations(data: dict) -> dict | None:
    """Collects what each answering tool actually used, from the same
    source logs the chart feature already reads - RAG gives the source
    document FILENAMES (not just opaque chunk ids), NL2SQL gives the
    actual SQL it ran (or which semantic-layer metric, if no SQL was
    generated), Tavily gives the URLs its search result came from.
    Returns None if there's nothing to cite (e.g. a guardrail block)."""
    rag_files = []
    for entry in data.get("rag_source_log") or []:
        rag_files.extend(entry.get("source_files") or [])

    nl2sql_entries = []
    for entry in data.get("nl2sql_source_log") or []:
        if entry.get("sql"):
            nl2sql_entries.append(entry["sql"])
        elif entry.get("metric_used"):
            nl2sql_entries.append(f"semantic layer metric: {entry['metric_used']}")

    tavily_urls = []
    for entry in data.get("tavily_source_log") or []:
        tavily_urls.extend(entry.get("urls") or [])

    if not rag_files and not nl2sql_entries and not tavily_urls:
        return None
    return {"rag_files": rag_files, "nl2sql_entries": nl2sql_entries, "tavily_urls": tavily_urls}


def _render_citations(citations: dict | None, key_suffix: str):
    if not citations:
        return
    with st.popover("🔎 Sources"):
        for filename in dict.fromkeys(citations["rag_files"]):  # de-dup, keep order
            st.markdown(f"📄 **Document:** {filename}")
        for sql in citations["nl2sql_entries"]:
            st.markdown("🗄️ **Database query:**")
            st.code(sql, language="sql")
        for url in dict.fromkeys(citations["tavily_urls"]):
            st.markdown(f"🌐 [{url}]({url})")


# --- Reasoning trail (Day 17/18, this pass) -----------------------------------
def _build_reasoning_summary(data: dict) -> list[str]:
    """The same readable summary run_chat_v3.py's own CLI prints AFTER
    getting a result back (NL2SQL semantic-layer-vs-generated-SQL, RAG
    groundedness) - that formatting only ever lived in the CLI script,
    never in the shared pipeline, so it never reached the API/UI until
    now. Nothing new is computed here - every field already exists on
    the /ask(/stream) response; this just formats it the same way."""
    if data.get("blocked_by_guardrail"):
        return ["Blocked by the input guardrail - nothing else ran for this question."]
    if data.get("from_cache"):
        return [f"Answered from the Redis cache ({data['cache_type']} match) - no LLM or tool call ran for this question."]

    lines = []
    for entry in data.get("nl2sql_source_log") or []:
        if entry.get("source") == "semantic_layer":
            lines.append(f"NL2SQL — picked from the semantic model (metric: {entry['metric_used']}) for: {entry['subtask']!r}")
        else:
            lines.append(f"NL2SQL — not found in the semantic model; the LLM generated its own SQL for: {entry['subtask']!r}")
    for entry in data.get("rag_source_log") or []:
        verdict = "VERIFIED grounded" if entry.get("grounded") else f"WARNING - possible unsupported claim ({entry.get('unsupported_claims')})"
        lines.append(f"RAG groundedness ({entry['subtask']!r}): {verdict}")
    for entry in data.get("tavily_source_log") or []:
        url_count = len(entry.get("urls") or [])
        lines.append(f"Tavily search ({entry['subtask']}): {url_count} source link(s) found")
    return lines


def _render_reasoning_trail(reasoning_trail: dict | None, key_suffix: str):
    if not reasoning_trail:
        return
    with st.expander("🧠 Reasoning trail"):
        summary_lines = reasoning_trail.get("summary_lines") or []
        if summary_lines:
            st.markdown("**Summary**")
            for line in summary_lines:
                st.markdown(f"- {line}")

        progress_log = reasoning_trail.get("progress_log") or []
        if progress_log:
            st.markdown("**Full step-by-step trace** (same as this app's own terminal)")
            st.code("\n".join(progress_log), language=None)


def _render_answer(content: str, chart_rows: list[dict] | None, caption: str | None,
                    citations: dict | None, reasoning_trail: dict | None, key_suffix: str):
    """One answer, laid out as text (+ caption + sources + reasoning
    trail) on the left and its chart - if this question has one -
    directly visible on the RIGHT, at the top of the answer, no click
    needed. Replaces the earlier popover: a popover's own fixed width
    got clipped at the page edge, forcing a scrollbar just to see one
    chart - a column has no such ceiling, and sits right where the user
    asked for it (beside the answer, not buried after a long block of text)."""
    if chart_rows:
        col_text, col_chart = st.columns([3, 2], gap="medium")
    else:
        col_text, col_chart = st.container(), None

    with col_text:
        st.markdown(content)
        if caption:
            st.caption(caption)
        _render_citations(citations, key_suffix)
        _render_reasoning_trail(reasoning_trail, key_suffix)

    if col_chart is not None:
        with col_chart:
            png_bytes = _render_chart_png(chart_rows)
            if png_bytes is None:
                st.caption("Couldn't find a plottable column in this result.")
            else:
                st.image(png_bytes, use_container_width=True)
                st.download_button(
                    "⬇ Download chart", data=png_bytes, file_name="nexus_chart.png",
                    mime="image/png", key=f"dl_{key_suffix}", use_container_width=True,
                )


# --- Main chat panel ---------------------------------------------------------
def render_chat():
    for i, message in enumerate(st.session_state.messages):
        with st.chat_message(message["role"]):
            if message["role"] == "assistant":
                _render_answer(
                    message["content"], message.get("chart_rows"), message.get("caption"),
                    message.get("citations"), message.get("reasoning_trail"), key_suffix=f"hist_{i}",
                )
            else:
                st.markdown(message["content"])

    question = st.chat_input("Ask Nexus anything...")
    if not question:
        return

    st.session_state.messages.append({
        "role": "user", "content": question, "chart_rows": None, "citations": None, "caption": None,
    })
    with st.chat_message("user"):
        st.markdown(question)

    data = None
    chart_rows = None
    citations = None
    caption = None
    reasoning_trail = None
    progress_log = []

    with st.chat_message("assistant"):
        status_box = st.status("Thinking...", expanded=True)
        with status_box:
            try:
                resp = requests.post(
                    f"{API_BASE_URL}/ask/stream",
                    json={"question": question, "session_id": st.session_state.session_id},
                    headers=_auth_headers(),
                    stream=True,
                    timeout=(10, 300),
                    # (connect timeout, read timeout per chunk) - generous on the
                    # read side since a compound 3-tool question genuinely takes a
                    # while; a truly dead connection still times out, just not
                    # prematurely on a slow-but-alive one like the old flat 120s did.
                )
            except requests.exceptions.ConnectionError:
                st.error(f"Can't reach the Nexus API at {API_BASE_URL}.")
                status_box.update(label="Couldn't reach the API", state="error")
                resp = None
            except requests.exceptions.Timeout:
                st.error("The request timed out - this question may be taking unusually long.")
                status_box.update(label="Timed out", state="error")
                resp = None

            if resp is not None and resp.status_code == 401:
                st.error("Your session expired - please log in again.")
                status_box.update(label="Session expired", state="error")
                _logout()
                resp = None

            if resp is not None:
                for line in resp.iter_lines():
                    if not line:
                        continue
                    event = json.loads(line)
                    if event["type"] == "progress":
                        st.write(event["message"])
                        status_box.update(label=event["message"].strip()[:80])
                        progress_log.append(event["message"])
                    elif event["type"] == "error":
                        st.error(event["message"])
                        status_box.update(label="Something went wrong", state="error")
                    elif event["type"] == "final":
                        data = event

                if data is None:
                    st.error("The connection ended without a final answer.")
                    status_box.update(label="Something went wrong", state="error")
                else:
                    status_box.update(label="Done", state="complete", expanded=False)

        if data is not None:
            st.session_state.session_id = data["session_id"]

            caption = None
            if data.get("blocked_by_guardrail"):
                caption = "Blocked by the input guardrail."
            elif data.get("from_cache"):
                caption = f"Answered from cache ({data['cache_type']} match)."
            elif data.get("sub_agents_called"):
                caption = f"Answered via: {', '.join(data['sub_agents_called'])}"

            chart_rows = _extract_chart_rows(data.get("nl2sql_source_log"))
            citations = _build_citations(data)
            reasoning_trail = {
                "summary_lines": _build_reasoning_summary(data),
                "progress_log": progress_log,
            }
            _render_answer(data["answer"], chart_rows, caption, citations, reasoning_trail, key_suffix="live_new")

    if data is None:
        return

    st.session_state.messages.append({
        "role": "assistant", "content": data["answer"], "chart_rows": chart_rows,
        "citations": citations, "caption": caption, "reasoning_trail": reasoning_trail,
    })

    # Forces a full script rerun so the sidebar's session list (fetched at
    # the TOP of the script, before this /ask call even ran) picks up a
    # brand-new session or an updated title - without this, the answer
    # above renders correctly but the sidebar looks stale until some
    # unrelated later interaction happens to rerun the script anyway.
    st.rerun()


# --- Entry point --------------------------------------------------------------
if not st.session_state.token:
    render_login()
else:
    render_sidebar()
    st.title("Nexus")
    render_chat()
