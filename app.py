"""Streamlit app: login page, Ask page with citations and trace, and the Admin page."""

import time
from datetime import date

import pandas as pd
import streamlit as st

from src.auth import current_user, list_users, login, seed_demo_users, unlock_user
from src.config import get_config
from src.db import init_db
from src.generation import citation_label
from src.pipeline import load_system
from src.security import admin_alerts, recent_events

# Rajesh's audit module plugs in later - until it exists the app simply runs without feedback buttons
try:
    from src.audit import save_feedback
except ImportError:
    save_feedback = None

st.set_page_config(page_title="Policy Q&A Assistant", page_icon="📘", layout="wide")


@st.cache_resource(show_spinner="Loading policies and building the search indexes...")
def boot():
    # runs once per server start: database tables, demo users, then the heavy stuff (models + indexes)
    init_db()
    seed_demo_users()
    pipeline, retriever, report = load_system()
    return pipeline, retriever, report


pipeline, retriever, ingest_report = boot()


# ---------------------------------------------------------------- login

def show_login():
    st.title("📘 Policy Q&A Assistant")
    st.caption("Northwind Technologies · answers come only from approved policy documents, with citations")

    with st.form("login"):
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Log in", type="primary")

    if submitted:
        result = login(username, password)
        if result["ok"]:
            st.session_state.token = result["token"]
            st.rerun()
        else:
            st.error(result["error"])

    with st.expander("Demo accounts"):
        st.markdown(
            "- `admin` (Admin) · `hr` (HR) · `auditor` (Auditor) · `employee` (Employee)\n"
            "- Passwords are set in `.env` / Streamlit Secrets"
        )


# check the token on every rerun - if it expired or the account got locked, back to login
user = current_user(st.session_state.get("token"))
if not user:
    if st.session_state.get("token"):
        st.session_state.clear()
        st.warning("Your session has ended. Please log in again.")
    show_login()
    st.stop()


# ---------------------------------------------------------------- sidebar

with st.sidebar:
    st.markdown(f"**{user['username']}**  \nRole: `{user['role']}`")
    if st.button("Log out"):
        st.session_state.clear()
        st.rerun()

    pages = ["Ask"]
    if user["role"] == "Admin":
        pages.append("Admin")
    page = st.radio("Go to", pages)

    # only admins can pretend it's a different day - this is how we demo policy expiry live
    as_of = date.today()
    if user["role"] == "Admin":
        st.divider()
        as_of = st.date_input("As-of date (demo)", value=date.today(),
                              help="Answer as if today were this date - used to show expiry working.")


# ---------------------------------------------------------------- ask page

STATUS_STYLE = {
    "Answered": ("✅", st.success),
    "Abstained": ("🛑", st.warning),
    "Partial": ("⚠️", st.warning),
    "Blocked": ("⛔", st.error),
}


def body_only(text: str) -> str:
    # chunks start with "Title vX | Section | ..." for search purposes; strip that for display
    parts = text.split(" | ", 2)
    return parts[-1] if len(parts) == 3 else text


def show_conflict(conflict: dict):
    # version check result (Sharad's versioning.py) - shown only when the pipeline sends one
    st.warning(f"⚠️ Version notice: {conflict.get('message')}")
    others = conflict.get("others") or []
    if others:
        with st.expander("Other versions that matched"):
            for o in others:
                st.markdown(f"**v{o.get('version')}** ({o.get('status')}, effective {o.get('effective_date')}) "
                            f"- {o.get('section')}")
                st.caption(o.get("excerpt", ""))


def show_feedback(audit_id: int):
    # thumbs up/down go into the audit log, linked to this exact answer
    if not save_feedback or not audit_id:
        return
    if st.session_state.get("feedback_for") == audit_id:
        st.caption("Thanks - your feedback was recorded.")
        return
    c1, c2, c3 = st.columns([1, 1, 6])
    comment = c3.text_input("Comment (optional)", key=f"comment_{audit_id}", label_visibility="collapsed",
                            placeholder="Optional comment for the reviewer")
    if c1.button("👍", key=f"up_{audit_id}"):
        save_feedback(audit_id, "up", comment)
        st.session_state.feedback_for = audit_id
        st.rerun()
    if c2.button("👎", key=f"down_{audit_id}"):
        save_feedback(audit_id, "down", comment)
        st.session_state.feedback_for = audit_id
        st.rerun()


def show_ask():
    st.title("Ask a policy question")
    st.caption(f"Answering as **{user['role']}** · policies valid on **{as_of.isoformat()}**")

    with st.form("ask"):
        question = st.text_input("Your question", placeholder="e.g. When must travel expense claims be submitted?")
        asked = st.form_submit_button("Ask", type="primary")

    if asked and question.strip():
        with st.spinner("Searching the policies..."):
            # role and username come from the verified token - nothing the user types can change them.
            # username matters for enforcement: warnings and locks go to the right account.
            st.session_state.last = pipeline.invoke({
                "question": question.strip(),
                "username": user["username"],
                "role": user["role"],
                "as_of": as_of,
                "started_at": time.time(),
            })
        # a lock applied by this very question should end the session straight away
        if current_user(st.session_state.get("token")) is None:
            st.rerun()

    out = st.session_state.get("last")
    if not out:
        return

    icon, box = STATUS_STYLE.get(out["status"], ("ℹ️", st.info))
    box(f"{icon} {out['status']}")
    st.markdown(out["answer"])

    if out.get("conflict"):
        show_conflict(out["conflict"])

    # a blocked question never reaches the search, so there may be no retrieval at all
    retrieval = out.get("retrieval")

    if retrieval and out["status"] in {"Answered", "Partial"} and retrieval["docs"]:
        st.subheader("Sources")
        # only show sections that actually cleared the evidence bar - the weaker
        # candidates are still visible in the trace below for anyone curious
        threshold = get_config()["retrieval"]["abstain_threshold"]
        relevant = [d for d in retrieval["docs"] if d.metadata.get("rerank_score", threshold) >= threshold]
        for d in relevant or retrieval["docs"][:1]:
            m = d.metadata
            with st.expander(f"{citation_label(m)}  ·  score {m.get('rerank_score', '-')}"):
                st.caption(f"Status: {m.get('status')} · Effective: {m.get('effective_date')} · "
                           f"Expiry: {m.get('expiry_date')} · File: {m.get('source')}")
                st.write(body_only(d.page_content))

    show_feedback(out.get("audit_id"))

    with st.expander("🔍 Why this answer? (trace)"):
        if out["status"] == "Blocked":
            # stopped by the input guard before any search or model call
            c1, c2, c3 = st.columns(3)
            c1.metric("Stopped by", "Input guard")
            c2.metric("Rule", out.get("block_rule") or "-")
            c3.metric("Action", out.get("enforcement") or "-")
            st.caption(f"Category: {out.get('reason') or '-'} · Severity: {out.get('severity') or '-'} · "
                       "No search was run and no model was called.")
            return

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Access level", retrieval["access_level"])
        c2.metric("Top score", retrieval["top_score"] if retrieval["top_score"] is not None else "-")
        c3.metric("Model", out.get("model") or "not called")
        c4.metric("LLM time", f"{out.get('llm_latency_ms', 0)} ms")

        def row(d):
            return {"chunk": d.metadata["chunk_id"], "rerank score": d.metadata.get("rerank_score"),
                    "fused rank": d.metadata.get("fused_rank"), "status": d.metadata.get("status"),
                    "date check": d.metadata.get("date_status")}

        rows = [row(d) for d in retrieval["docs"]] + [row(d) for d in retrieval["expired"]]
        if rows:
            st.dataframe(pd.DataFrame(rows), hide_index=True)
        if out.get("sanitized_chunks"):
            st.caption(f"🧹 Removed hidden instructions from: {', '.join(out['sanitized_chunks'])}")
        if out.get("citations"):
            st.caption("Citation check: " + ", ".join(
                f"{'✅' if c['valid'] else '❌'} {c['citation']}" for c in out["citations"]))
        st.caption(f"Search mode: {retrieval['mode']} · As-of date: {retrieval['as_of']} · "
                   f"Reason: {out.get('reason') or '-'}")


# ---------------------------------------------------------------- admin page

def show_admin():
    st.title("Admin")

    alerts = admin_alerts()
    if alerts:
        st.error(f"🚨 {len(alerts)} security alert(s): lockouts or high-severity attempts")
        st.dataframe(pd.DataFrame(alerts)[["ts", "username", "role", "rule", "severity", "action"]], hide_index=True)

    st.subheader("Users")
    users = list_users()
    st.dataframe(pd.DataFrame(users), hide_index=True)
    locked = [u["username"] for u in users if u.get("locked_until")]
    if locked:
        c1, c2 = st.columns([2, 1])
        who = c1.selectbox("Locked account", locked)
        if c2.button("Unlock account"):
            unlock_user(who)
            st.success(f"{who} unlocked.")
            st.rerun()

    st.subheader("Security events")
    events = recent_events()
    if events:
        st.dataframe(pd.DataFrame(events)[["ts", "username", "role", "question", "rule", "category", "severity", "action"]],
                     hide_index=True)
    else:
        st.caption("No security events yet.")

    st.subheader("Ingestion report")
    st.dataframe(pd.DataFrame(ingest_report), hide_index=True)

    st.info("Restricted-topic editor, expiring policies, audit log, Compare and Evaluation tabs arrive next.")


if page == "Admin":
    show_admin()
else:
    show_ask()