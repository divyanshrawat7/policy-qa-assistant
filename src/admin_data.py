"""Data functions behind the Admin page: restricted topics, users, security events and policy lifecycle.

Owner: Rajesh. No Streamlit here - Divyansh's app.py calls these and draws the page.
"""

from datetime import date, timedelta

from src.auth import create_user, list_users, unlock_user, valid_roles
from src.db import execute, fetch_all
from src.retrieval import date_status, parse_date
from src.security import admin_alerts, recent_events

SEVERITIES = ("low", "medium", "high")


# ---------------------------------------------------------------- restricted topics

def get_topics() -> list[dict]:
    return fetch_all("SELECT * FROM restricted_topics ORDER BY topic")


def _clean_roles(roles: str) -> str:
    # keep only real role names, so a typo can't silently open a topic to nobody
    names = [r.strip() for r in roles.split(",") if r.strip() in valid_roles()]
    return ",".join(names) or "Admin"


def add_topic(topic: str, keywords: str, allowed_roles: str, refusal_message: str, severity: str = "low") -> tuple[bool, str]:
    topic = topic.strip().lower()
    if not topic or not keywords.strip() or not refusal_message.strip():
        return False, "Topic, keywords and refusal message are all required."
    if severity not in SEVERITIES:
        return False, f"Severity must be one of {', '.join(SEVERITIES)}."
    if fetch_all("SELECT id FROM restricted_topics WHERE topic = ?", (topic,)):
        return False, "That topic already exists."
    execute(
        "INSERT INTO restricted_topics (topic, keywords, allowed_roles, refusal_message, severity) VALUES (?, ?, ?, ?, ?)",
        (topic, keywords.strip().lower(), _clean_roles(allowed_roles), refusal_message.strip(), severity),
    )
    return True, f"Topic '{topic}' added. It applies from the next question."


def update_topic(topic_id: int, keywords: str, allowed_roles: str, refusal_message: str, severity: str) -> tuple[bool, str]:
    if severity not in SEVERITIES:
        return False, f"Severity must be one of {', '.join(SEVERITIES)}."
    execute(
        "UPDATE restricted_topics SET keywords = ?, allowed_roles = ?, refusal_message = ?, severity = ? WHERE id = ?",
        (keywords.strip().lower(), _clean_roles(allowed_roles), refusal_message.strip(), severity, topic_id),
    )
    return True, "Topic updated."


def set_topic_active(topic_id: int, active: bool) -> None:
    # switching off is safer than deleting - the history of why it existed stays
    execute("UPDATE restricted_topics SET active = ? WHERE id = ?", (1 if active else 0, topic_id))


def delete_topic(topic_id: int) -> None:
    execute("DELETE FROM restricted_topics WHERE id = ?", (topic_id,))


# ---------------------------------------------------------------- users and security

def get_users() -> list[dict]:
    return list_users()


def add_user(username: str, password: str, role: str) -> tuple[bool, str]:
    return create_user(username, password, role)


def unlock(username: str) -> None:
    unlock_user(username)


def get_security_events(limit: int = 200) -> list[dict]:
    return recent_events(limit)


def get_alerts() -> list[dict]:
    return admin_alerts()


# ---------------------------------------------------------------- policy lifecycle

def policy_overview(chunks, as_of: date | None = None) -> list[dict]:
    # one row per document (not per section), with whether it is usable on the given day
    as_of = as_of or date.today()
    seen = {}
    for c in chunks:
        m = c.metadata
        if m["source"] in seen:
            continue
        seen[m["source"]] = {
            "file": m["source"], "title": m["title"], "version": m["version"], "status": m["status"],
            "visibility": m["visibility"], "effective_date": m["effective_date"], "expiry_date": m["expiry_date"],
            "today": date_status(m, as_of),
        }
    return sorted(seen.values(), key=lambda r: (r["title"], r["version"]))


def get_expiring_policies(chunks, days: int = 10, as_of: date | None = None) -> list[dict]:
    # policies that expire within the next `days` days, so owners can renew them in time
    as_of = as_of or date.today()
    soon = []
    for row in policy_overview(chunks, as_of):
        end = parse_date(row["expiry_date"])
        if end and as_of <= end <= as_of + timedelta(days=days):
            soon.append({**row, "days_left": (end - as_of).days})
    return soon
