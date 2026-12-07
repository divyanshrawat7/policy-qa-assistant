"""Enforcement: every blocked request is recorded, and repeat offenders get warned, then temporarily locked.

The AI never punishes anyone on its own - it blocks, records the evidence and alerts an admin.
Any real disciplinary step is a human decision.
"""

from datetime import datetime, timedelta, timezone

from src.auth import lock_user
from src.config import get_config
from src.db import execute, fetch_all, fetch_one, now_iso

# categories caused by the user's own request - these count towards the lock.
# "document" events (an injection found inside a policy file) are logged but never held against a user.
USER_CATEGORIES = ("restricted_topic", "prompt_injection")


def count_recent_violations(username: str) -> int:
    hours = get_config()["enforcement"]["window_hours"]
    since = (datetime.now(timezone.utc) - timedelta(hours=hours)).isoformat(timespec="seconds")
    placeholders = ",".join("?" for _ in USER_CATEGORIES)
    row = fetch_one(
        f"SELECT COUNT(*) AS n FROM security_events WHERE username = ? AND ts >= ? AND category IN ({placeholders})",
        (username, since, *USER_CATEGORIES),
    )
    return row["n"]


def record_violation(username: str, role: str, question: str, rule: str, category: str, severity: str) -> dict:
    cfg = get_config()["enforcement"]
    event_id = execute(
        "INSERT INTO security_events (ts, username, role, question, rule, category, severity, action) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (now_iso(), username, role, question, rule, category, severity, "logged"),
    )

    # document-level events are just recorded for the admin
    if category not in USER_CATEGORIES or not username or username == "anonymous":
        return {"action": "logged", "count": 0, "locked_until": None}

    count = count_recent_violations(username)

    # graded response: a first innocent question is only logged; trying again, or trying
    # to trick the system (high severity), gets a visible warning; hitting the limit locks the account
    if count >= cfg["max_violations"]:
        action = "locked"
        locked_until = lock_user(username, cfg["lock_minutes"])
    elif count >= 2 or severity == "high":
        action, locked_until = "warned", None
    else:
        action, locked_until = "logged", None

    execute("UPDATE security_events SET action = ? WHERE id = ?", (action, event_id))
    return {"action": action, "count": count, "locked_until": locked_until}


def recent_events(limit: int = 200) -> list[dict]:
    return fetch_all("SELECT * FROM security_events ORDER BY id DESC LIMIT ?", (limit,))


def admin_alerts() -> list[dict]:
    # what the admin dashboard shows as alerts: lockouts and anything high severity
    return fetch_all(
        "SELECT * FROM security_events WHERE action = 'locked' OR severity = 'high' ORDER BY id DESC LIMIT 50"
    )
