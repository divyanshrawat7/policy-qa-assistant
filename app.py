"""Streamlit app: login page, Ask page with citations and trace, and the Admin page."""

import json
import re
import tempfile
import time
from datetime import date
from pathlib import Path

import pandas as pd
import streamlit as st

from src.auth import current_user, list_users, login, seed_demo_users, unlock_user
from src.config import get_config, project_path
from src.db import init_db
from src.generation import citation_label
from src.ingestion import SUPPORTED, ingest_file_chain
from src.pipeline import load_system
from src.security import admin_alerts, recent_events
from src.admin_data import (add_topic, add_user, delete_topic, get_expiring_policies, get_topics,
                            policy_overview, set_topic_active)
from src.audit import audit_summary, get_audit_log, save_feedback
from src.compare import comparable_sections, compare_sections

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

    pages = ["Ask", "Compare"]
    if user["role"] in {"Admin", "Auditor"}:
        pages += ["Audit log", "Evaluation"]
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
    if out.get("intent") == "compare" and out["status"] != "Blocked":
        st.info("💡 Comparing two clauses? The **Compare** tab puts them side by side with citations.")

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

MAX_UPLOAD_MB = 5


def show_upload():
    st.subheader("Upload a policy")
    st.caption("PDF, DOCX or TXT, up to 5 MB. Start the file with the metadata header (Title, Version, Effective date, "
               "Expiry date, Status, Visibility, Policy owner) - anything missing is marked 'unknown' and flagged in answers.")
    file = st.file_uploader("Policy document", type=["pdf", "docx", "txt"], key="policy_upload")
    replace = st.checkbox("Replace a file with the same name if it exists")
    if not file or not st.button("Add to the knowledge base", type="primary"):
        return

    # never trust the name or size the browser sends: keep only safe characters and check the size ourselves
    name = re.sub(r"[^A-Za-z0-9._-]", "_", Path(file.name).name)
    data = file.getvalue()
    if Path(name).suffix.lower() not in SUPPORTED:
        st.error("Only PDF, DOCX and TXT files are accepted.")
        return
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        st.error(f"File is larger than {MAX_UPLOAD_MB} MB.")
        return

    target = project_path(get_config()["paths"]["policies_dir"]) / name
    if target.exists() and not replace:
        st.error(f"{name} already exists. Tick 'Replace' to overwrite it.")
        return

    # parse it in a throwaway folder first - it only joins the knowledge base if it actually reads into sections
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp = Path(tmp_dir) / name
        tmp.write_bytes(data)
        try:
            chunks = ingest_file_chain.invoke(str(tmp))
        except Exception as e:
            st.error(f"Could not read this file: {e}")
            return
    if not chunks:
        st.error("No text could be extracted from this file (is it a scanned image?).")
        return
    target.write_bytes(data)

    m = chunks[0].metadata
    st.session_state.upload_note = (
        f"✅ Added **{name}**: {len(chunks)} sections · {m.get('title')} v{m.get('version')} · "
        f"status {m.get('status')} · visibility {m.get('visibility')} · effective {m.get('effective_date')} · "
        f"expiry {m.get('expiry_date')}. Search indexes rebuilt."
    )
    # drop the cached indexes so the next run rebuilds them with the new document included
    boot.clear()
    st.session_state.pop("last", None)
    st.rerun()


def show_admin():
    st.title("Admin")
    if st.session_state.get("upload_note"):
        st.success(st.session_state.pop("upload_note"))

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

    st.subheader("Restricted topics")
    st.caption("Questions on these topics are refused for roles that aren't listed - changes apply from the next question.")
    topics = get_topics()
    if topics:
        st.dataframe(pd.DataFrame(topics)[["id", "topic", "keywords", "allowed_roles", "severity", "active"]], hide_index=True)
        c1, c2, c3 = st.columns([2, 1, 1])
        chosen = c1.selectbox("Topic", topics, format_func=lambda t: f"{t['topic']} ({'on' if t['active'] else 'off'})")
        if c2.button("Turn on / off"):
            set_topic_active(chosen["id"], not chosen["active"])
            st.rerun()
        if c3.button("Delete topic"):
            delete_topic(chosen["id"])
            st.rerun()
    with st.expander("Add a restricted topic"):
        with st.form("add_topic"):
            name = st.text_input("Topic name", placeholder="e.g. medical records")
            keywords = st.text_input("Keywords (comma separated)", placeholder="medical record, diagnosis")
            roles = st.multiselect("Roles allowed to ask", ["Employee", "HR", "Auditor", "Admin"], default=["HR", "Admin"])
            refusal = st.text_input("Refusal message", placeholder="This information isn't available through this assistant.")
            severity = st.selectbox("Severity", ["low", "medium", "high"])
            if st.form_submit_button("Add topic"):
                ok, msg = add_topic(name, keywords, ",".join(roles), refusal, severity)
                (st.success if ok else st.error)(msg)

    st.subheader("Policy lifecycle")
    st.caption(f"Status of every policy on {as_of.isoformat()} (change the as-of date in the sidebar to preview).")
    st.dataframe(pd.DataFrame(policy_overview(retriever.chunks, as_of)), hide_index=True)
    expiring = get_expiring_policies(retriever.chunks, days=10, as_of=as_of)
    if expiring:
        for p in expiring:
            st.warning(f"⏳ {p['title']} v{p['version']} expires on {p['expiry_date']} ({p['days_left']} days left)")
    else:
        st.caption("No policies expire in the next 10 days.")

    with st.expander("Create a user"):
        with st.form("add_user"):
            new_name = st.text_input("Username")
            new_pw = st.text_input("Password (min 8 characters)", type="password")
            new_role = st.selectbox("Role", ["Employee", "HR", "Auditor", "Admin"])
            if st.form_submit_button("Create user"):
                ok, msg = add_user(new_name, new_pw, new_role)
                (st.success if ok else st.error)(msg)

    show_upload()

    st.subheader("Ingestion report")
    st.dataframe(pd.DataFrame(ingest_report), hide_index=True)


# ---------------------------------------------------------------- compare page

def show_compare():
    st.title("Compare two clauses")
    st.caption("Pick two sections - for example two versions of the same policy - and see only the differences the text supports.")
    options = comparable_sections(retriever.chunks, user["role"])
    labels = {o["chunk_id"]: o["label"] for o in options}
    ids = list(labels)
    default_a = ids.index("travel_policy_v1__section_4") if "travel_policy_v1__section_4" in ids else 0
    default_b = ids.index("travel_policy_v2__section_4") if "travel_policy_v2__section_4" in ids else min(1, len(ids) - 1)
    c1, c2 = st.columns(2)
    a = c1.selectbox("Section A", ids, index=default_a, format_func=labels.get)
    b = c2.selectbox("Section B", ids, index=default_b, format_func=labels.get)
    if st.button("Compare", type="primary"):
        with st.spinner("Comparing..."):
            st.session_state.compare = compare_sections(retriever.chunks, a, b, user["role"])
    res = st.session_state.get("compare")
    if not res:
        return
    if not res["ok"]:
        st.error(res["error"])
        return
    st.markdown(res["table"])
    for d in res["sources"]:
        with st.expander(citation_label(d.metadata)):
            st.write(body_only(d.page_content))


# ---------------------------------------------------------------- audit log page

def show_audit():
    st.title("Audit log")
    s = audit_summary()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Questions", s["total_questions"])
    c2.metric("Avg response", f"{s['avg_latency_ms']} ms")
    c3.metric("👍", s["thumbs_up"])
    c4.metric("👎", s["thumbs_down"])
    if s["by_status"]:
        st.bar_chart(pd.Series(s["by_status"], name="questions"))
    rows = get_audit_log(user["role"])
    if rows:
        cols = ["ts", "username", "role", "question", "intent", "status", "answer", "citations",
                "conflict_flag", "safety_event", "latency_ms", "model", "feedback", "comment"]
        st.dataframe(pd.DataFrame(rows)[[c for c in cols if c in rows[0]]], hide_index=True)
    else:
        st.caption("No questions logged yet.")


# ---------------------------------------------------------------- evaluation page

def show_evaluation():
    st.title("Evaluation")
    st.caption("Results from `python -m eval.run_eval` (run offline - it makes many Gemini calls). "
               "Config A = FAISS only, Config B = BM25 + FAISS + RRF + cross-encoder.")
    eval_dir = Path(__file__).resolve().parent / "eval"
    summary_file = eval_dir / "summary.json"
    if not summary_file.exists():
        st.info("No results yet. Run `python -m eval.run_eval` and commit eval/summary.json.")
        return
    summary = json.loads(summary_file.read_text())
    table = pd.DataFrame(summary)
    table.index.name = "metric"
    st.subheader("Config A vs Config B")
    st.dataframe(table)
    if (eval_dir / "results.csv").exists():
        st.subheader("Per-question results (safety checks)")
        st.dataframe(pd.read_csv(eval_dir / "results.csv"), hide_index=True)
    if (eval_dir / "ragas_results.csv").exists():
        st.subheader("RAGAS scores (Gemini as judge)")
        st.dataframe(pd.read_csv(eval_dir / "ragas_results.csv"), hide_index=True)


if page == "Admin":
    show_admin()
elif page == "Compare":
    show_compare()
elif page == "Audit log":
    show_audit()
elif page == "Evaluation":
    show_evaluation()
else:
    show_ask()
