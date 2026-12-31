"""
ui/streamlit_app.py

Frontend build (Day 17/18), Phases 1-3 - the login-gated, ChatGPT/Claude-
style chat screen. Talks ONLY to api/main.py over HTTP (via `requests`),
never by importing graph/services modules directly - Streamlit and
FastAPI are two separate processes, exactly as they'll be on AWS later.

Per-session document upload is deliberately NOT here - see Day 15 -
Frontend Build Plan.docx's "Deferred" section (waits for real S3 access).

Chart option (per-question, not per-session): a "📊 Chart" dropdown below
an answer that came from NL2SQL with chart-worthy rows (2+ rows, at
least one numeric column) - full page width once opened, never squeezed
next to the answer text (an earlier pass tried a side-by-side column;
a long answer looked cramped next to it - a full-width dropdown fixes
that, same pattern as Sources/Reasoning trail below it). Built with
matplotlib + seaborn (seaborn only changes the STYLE - theme, palette,
gridlines, value labels - matplotlib still does the actual drawing and
PNG export). Persisted server-side (conversation_turns.extras, Day
17/18's feedback pass) - a question reloaded from a past session's
history now shows the SAME chart a live one would, not just its answer
text.

Reasoning trail (same pass): a "🧠 Reasoning trail" dropdown under each
answer - a readable summary (cache hit/miss, NL2SQL semantic-layer-vs-
generated-SQL, RAG groundedness - the same formatting run_chat_v3.py's
OWN CLI prints after getting a result, never previously reachable
through the API) plus the full raw step-by-step trace, wrapped to the
full dropdown width (st.text, not st.code - the latter forced its own
horizontal scrollbar on long lines). Also persisted server-side, same
as the chart above - survives both a page refresh and a reloaded past
session, not just the live browser tab that asked it.

Run (with api/main.py already running separately):
    streamlit run ui/streamlit_app.py
"""

import io
import json
import os

import jwt
import matplotlib
matplotlib.use("Agg")  # headless - never tries to open a GUI window, needed in a server process
import matplotlib.pyplot as plt
import pandas as pd
import requests
import seaborn as sns
import streamlit as st
from dotenv import load_dotenv

# API_BASE_URL = "http://127.0.0.1:8000"
API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")

# Baked into the image at build time (see Dockerfile.ui's BUILD_TIME arg and
# the CI/CD pipeline's "Build and push the frontend image" step) - shown in
# the footer so a glance at the live site confirms which deployment is
# actually running, without needing to check ECS. "local-dev" is what shows
# when running straight from the terminal, not via a built image.
BUILD_TIME = os.getenv("BUILD_TIME", "local-dev")

st.set_page_config(page_title="Nexus", page_icon="💬", layout="wide")

sns.set_theme(style="whitegrid")  # grid lines, cleaner default font/spacing than raw matplotlib

# Feedback pass - login surviving a page refresh. load_dotenv() here (not
# a full `import config`) on purpose: this process only ever needs the ONE
# secret below, not config.py's Postgres/Google/Tavily keys and their
# validation checks - Streamlit has no reason to depend on any of those.
load_dotenv()
JWT_SECRET_KEY = os.getenv("JWT_SECRET_KEY")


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
    st.query_params.clear()
    st.rerun()


def _restore_login_from_url():
    """A hard page refresh starts a brand-new Streamlit session -
    st.session_state resets to defaults every time - but the URL's own
    query parameters DO survive a refresh, so the JWT is carried there
    instead and re-verified (not just re-read) on every script run.

    Honest tradeoff, stated plainly: this puts the token in the visible
    address bar and browser history, rather than an invisible cookie.
    Acceptable for this personal/local app; worth upgrading to a real
    httpOnly cookie before any public deployment (Day 15's plan already
    flags signup/forgot-password as a separate later phase - this
    belongs in that same future pass).
    """
    if st.session_state.token is not None:
        return
    token = st.query_params.get("token")
    if not token:
        return
    try:
        claims = jwt.decode(token, JWT_SECRET_KEY, algorithms=["HS256"])
    except jwt.PyJWTError:
        st.query_params.clear()  # stale or tampered - drop it, back to the login page
        return
    st.session_state.token = token
    st.session_state.user_id = claims["user_id"]
    st.session_state.email = claims["email"]
    st.session_state.role = claims["role"]


_init_state()
_restore_login_from_url()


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
        except requests.exceptions.ConnectionError as e:
            print(f"[DEBUG] API_BASE_URL={API_BASE_URL!r} connection error: {e}")
            try:
                with open("/etc/resolv.conf") as f:
                    print(f"[DEBUG] /etc/resolv.conf:\n{f.read()}")
            except Exception as e2:
                print(f"[DEBUG] could not read /etc/resolv.conf: {e2}")
            try:
                with open("/etc/hosts") as f:
                    print(f"[DEBUG] /etc/hosts:\n{f.read()}")
            except Exception as e2:
                print(f"[DEBUG] could not read /etc/hosts: {e2}")
            st.error(f"Can't reach the Nexus API at {API_BASE_URL}. Is `uvicorn api.main:app` running?")
            return

        if resp.status_code == 200:
            data = resp.json()
            st.session_state.token = data["token"]
            st.session_state.user_id = data["user_id"]
            st.session_state.email = data["email"]
            st.session_state.role = data["role"]
            st.query_params["token"] = data["token"]  # survives a refresh - see _restore_login_from_url()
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




# --- Sidebar: account + new session (one compact row) + sessions list -------
def render_sidebar():
    with st.sidebar:
        col_account, col_new = st.columns([2, 1])
        with col_account:
            with st.popover("⚙️ Account", use_container_width=True):
                st.markdown(f"**{st.session_state.email}**")
                st.caption(f"Role: {st.session_state.role}")
                if st.button("Log out", use_container_width=True):
                    _logout()
        with col_new:
            if st.button("+ New", use_container_width=True, type="primary", help="Start a new session"):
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
            sid = session["id"]
            label = session["title"] or f"Session {sid}"
            is_current = sid == st.session_state.session_id
            confirm_key = f"confirm_delete_{sid}"

            if st.session_state.get(confirm_key):
                st.warning(f"Delete \"{label}\"? This can't be undone.")
                c1, c2 = st.columns(2)
                with c1:
                    if st.button("Delete", key=f"confirm_yes_{sid}", use_container_width=True, type="primary"):
                        _delete_session(sid)
                        st.session_state[confirm_key] = False
                        st.rerun()
                with c2:
                    if st.button("Cancel", key=f"confirm_no_{sid}", use_container_width=True):
                        st.session_state[confirm_key] = False
                        st.rerun()
            else:
                col_select, col_delete = st.columns([5, 1])
                with col_select:
                    if st.button(label, key=f"session_{sid}", use_container_width=True,
                                 type="secondary" if not is_current else "primary"):
                        _load_session(sid)
                        st.rerun()
                with col_delete:
                    if st.button("🗑", key=f"delete_{sid}", help="Delete this conversation"):
                        st.session_state[confirm_key] = True
                        st.rerun()


def _delete_session(session_id: int):
    resp = requests.delete(f"{API_BASE_URL}/sessions/{session_id}", headers=_auth_headers(), timeout=10)
    if resp.status_code != 200:
        st.error("Couldn't delete that conversation.")
        return
    if st.session_state.session_id == session_id:
        st.session_state.session_id = None
        st.session_state.messages = []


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
            # extras (feedback pass) - persisted server-side in Day 17/18's
            # new conversation_turns.extras column, so a RELOADED turn can
            # rebuild the exact same chart/citations/reasoning trail a live
            # one gets, using the SAME helper functions - no duplicated
            # logic. None for a cache-hit/blocked turn, or any turn asked
            # before this column existed - those fall back to no chart/
            # citations/trail, same as before this fix.
            extras = turn.get("extras") or {}
            chart_rows = _extract_chart_rows(extras.get("nl2sql_source_log")) if extras else None
            citations = _build_citations(extras) if extras else None
            reasoning_trail = None
            if extras:
                reasoning_trail = {
                    "summary_lines": _build_reasoning_summary(extras),
                    "progress_log": extras.get("progress_log") or [],
                }
            st.session_state.messages.append({
                "role": "assistant", "content": turn["answer"], "chart_rows": chart_rows,
                "citations": citations, "caption": None, "reasoning_trail": reasoning_trail,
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
            # st.code() does NOT wrap long lines - it renders a fixed-width
            # box with its OWN horizontal scrollbar, forcing left-right
            # scrolling to read one long line (feedback after the first
            # pass). st.text() wraps within the full available width
            # instead - no second scrollbar, and the expander itself
            # already spans the full page width (see _render_answer below),
            # so there's no narrow column squeezing it either.
            st.text("\n".join(progress_log))


def _render_chart(chart_rows: list[dict], key_suffix: str):
    with st.expander("📊 Chart", expanded=False):
        png_bytes = _render_chart_png(chart_rows)
        if png_bytes is None:
            st.caption("Couldn't find a plottable column in this result.")
            return
        st.image(png_bytes, use_container_width=True)
        st.download_button(
            "⬇ Download chart", data=png_bytes, file_name="nexus_chart.png",
            mime="image/png", key=f"dl_{key_suffix}", use_container_width=True,
        )


def _render_answer(content: str, chart_rows: list[dict] | None, caption: str | None,
                    citations: dict | None, reasoning_trail: dict | None, key_suffix: str):
    """The answer text ALWAYS gets the full message width - never
    squeezed into a narrower column next to a chart (feedback after the
    first pass: a long answer in a 3/5-width column looked cramped next
    to the chart). The chart, sources, and reasoning trail are each
    their own full-width dropdown below the text instead - visible on
    demand, never competing with the text for horizontal space, and each
    gets the full page width once opened rather than a column's slice of it."""
    st.markdown(content)
    if caption:
        st.caption(caption)
    if chart_rows:
        _render_chart(chart_rows, key_suffix)
    _render_citations(citations, key_suffix)
    _render_reasoning_trail(reasoning_trail, key_suffix)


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

st.caption(f"Build: {BUILD_TIME}")
