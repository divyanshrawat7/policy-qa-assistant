"""Audit trail (FR-08): every question, what was retrieved, the answer, citations, status and feedback.

Owner: Rajesh
"""

import json
import time
import uuid

from src.config import allowed_visibility
from src.db import connect, execute, fetch_all, now_iso


def ensure_columns() -> None:
    # adds a "restricted" marker to the audit table if it isn't there yet, without touching existing rows.
    # It lets us hide HR-only answers from anyone viewing the log who isn't allowed to see them.
    with connect() as conn:
        cols = {r["name"] for r in conn.execute("PRAGMA table_info(audit_log)").fetchall()}
        if "restricted" not in cols:
            conn.execute("ALTER TABLE audit_log ADD COLUMN restricted INTEGER DEFAULT 0")


def log_and_return(state: dict) -> dict:
    ensure_columns()
    retrieval = state.get("retrieval") or {"docs": []}
    docs = retrieval.get("docs", [])
    restricted = any(d.metadata.get("visibility") != "All" for d in docs)

    # total time if the app told us when the question started, otherwise just the LLM time
    started = state.get("started_at")
    latency = int((time.time() - started) * 1000) if started else state.get("llm_latency_ms", 0)

    audit_id = execute(
        "INSERT INTO audit_log (ts, query_id, username, role, question, intent, retrieved_ids, scores, answer, "
        "citations, status, conflict_flag, safety_event, latency_ms, model, restricted) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            now_iso(), str(uuid.uuid4())[:8], state.get("username"), state.get("role"), state.get("question"),
            state.get("intent", "ask"),
            json.dumps([d.metadata["chunk_id"] for d in docs]),
            json.dumps([d.metadata.get("rerank_score") for d in docs]),
            state.get("answer"),
            json.dumps([c["citation"] for c in state.get("citations") or []]),
            state.get("status"),
            1 if state.get("conflict") else 0,
            1 if (state.get("blocked") or state.get("sanitized_chunks")) else 0,
            latency, state.get("model"), 1 if restricted else 0,
        ),
    )
    return {**state, "audit_id": audit_id}


def save_feedback(audit_id: int, rating: str, comment: str = "") -> None:
    # rating is "up" or "down"; comment is optional free text from the reviewer
    execute("UPDATE audit_log SET feedback = ?, comment = ? WHERE id = ?", (rating, comment.strip() or None, audit_id))


def get_audit_log(viewer_role: str, limit: int = 200) -> list[dict]:
    ensure_columns()
    rows = fetch_all("SELECT * FROM audit_log ORDER BY id DESC LIMIT ?", (limit,))
    # someone without full access never sees the text of an answer built from restricted documents
    can_see_restricted = "HR-only" in allowed_visibility(viewer_role)
    for r in rows:
        if r.get("restricted") and not can_see_restricted:
            r["answer"] = "[restricted]"
    return rows


def audit_summary() -> dict:
    ensure_columns()
    rows = fetch_all("SELECT status, latency_ms, feedback FROM audit_log")
    total = len(rows)
    by_status = {}
    for r in rows:
        by_status[r["status"]] = by_status.get(r["status"], 0) + 1
    latencies = [r["latency_ms"] for r in rows if r["latency_ms"]]
    return {
        "total_questions": total,
        "by_status": by_status,
        "avg_latency_ms": int(sum(latencies) / len(latencies)) if latencies else 0,
        "thumbs_up": sum(1 for r in rows if r["feedback"] == "up"),
        "thumbs_down": sum(1 for r in rows if r["feedback"] == "down"),
    }
