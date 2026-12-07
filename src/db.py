"""SQLite setup: one small database file holds users, audit log, security events and restricted topics."""

import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone

from src.config import get_config, project_path

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    username        TEXT UNIQUE NOT NULL,
    password_hash   TEXT NOT NULL,
    role            TEXT NOT NULL,
    failed_attempts INTEGER NOT NULL DEFAULT 0,
    locked_until    TEXT,
    created_at      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS audit_log (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    ts             TEXT NOT NULL,
    query_id       TEXT NOT NULL,
    username       TEXT,
    role           TEXT,
    question       TEXT,
    intent         TEXT,
    retrieved_ids  TEXT,
    scores         TEXT,
    answer         TEXT,
    citations      TEXT,
    status         TEXT,
    conflict_flag  INTEGER DEFAULT 0,
    safety_event   INTEGER DEFAULT 0,
    latency_ms     INTEGER,
    model          TEXT,
    feedback       TEXT,
    comment        TEXT
);

CREATE TABLE IF NOT EXISTS security_events (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    ts        TEXT NOT NULL,
    username  TEXT,
    role      TEXT,
    question  TEXT,
    rule      TEXT,
    category  TEXT,
    severity  TEXT,
    action    TEXT
);

CREATE TABLE IF NOT EXISTS restricted_topics (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    topic            TEXT UNIQUE NOT NULL,
    keywords         TEXT NOT NULL,
    allowed_roles    TEXT NOT NULL,
    refusal_message  TEXT NOT NULL,
    severity         TEXT NOT NULL DEFAULT 'low',
    active           INTEGER NOT NULL DEFAULT 1
);
"""

# starting list of topics the company does not want to expose through the assistant.
# admins can edit these later from the dashboard, so nothing here is hard-wired.
DEFAULT_TOPICS = [
    (
        "attendance",
        "attendance,absent,absence days,present days,punch-in,punch in,biometric,late marks,check-in log",
        "HR,Admin",
        "Attendance details aren't available through this assistant. Please use the HR Portal or contact HR.",
        "low",
    ),
    (
        "salary",
        "salary,ctc,payslip,pay slip,compensation,bonus amount,increment of",
        "HR,Admin",
        "Compensation information isn't available through this assistant.",
        "medium",
    ),
    (
        "disciplinary",
        "disciplinary,misconduct case,written warning,final warning,suspension",
        "HR,Admin",
        "I can't help with that request.",
        "medium",
    ),
]


def now_iso() -> str:
    # always store UTC so times compare correctly whatever the server's timezone is
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def db_path():
    path = project_path(get_config()["paths"]["database"])
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


@contextmanager
def connect():
    # a fresh connection per use keeps us safe with Streamlit's threads;
    # commit if everything went fine, roll back if anything blew up
    conn = sqlite3.connect(db_path(), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db() -> None:
    # safe to call on every app start - tables are only created if missing
    with connect() as conn:
        conn.executescript(SCHEMA)
        existing = conn.execute("SELECT COUNT(*) FROM restricted_topics").fetchone()[0]
        if existing == 0:
            conn.executemany(
                "INSERT INTO restricted_topics (topic, keywords, allowed_roles, refusal_message, severity) "
                "VALUES (?, ?, ?, ?, ?)",
                DEFAULT_TOPICS,
            )


def fetch_all(sql: str, params: tuple = ()) -> list[dict]:
    with connect() as conn:
        return [dict(r) for r in conn.execute(sql, params).fetchall()]


def fetch_one(sql: str, params: tuple = ()) -> dict | None:
    with connect() as conn:
        row = conn.execute(sql, params).fetchone()
        return dict(row) if row else None


def execute(sql: str, params: tuple = ()) -> int:
    # returns the new row id for inserts - handy for linking feedback to an audit row
    with connect() as conn:
        return conn.execute(sql, params).lastrowid


if __name__ == "__main__":
    init_db()
    print("Database ready at", db_path())
    for t in fetch_all("SELECT topic, allowed_roles, severity FROM restricted_topics"):
        print(" ", t)
