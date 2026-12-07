"""Login and sessions: bcrypt-hashed passwords, signed JWT tokens, role checks and account lockout."""

import secrets
from datetime import datetime, timedelta, timezone

import bcrypt
import jwt

from src.config import get_config, get_secret
from src.db import execute, fetch_all, fetch_one, now_iso

GENERIC_LOGIN_ERROR = "Invalid username or password."

# If nobody set JWT_SECRET we still run, but with a throwaway key - tokens then die on restart.
# Fine for a quick local try, but set a real JWT_SECRET in .env / Streamlit Secrets for the demo.
_JWT_SECRET = get_secret("JWT_SECRET") or secrets.token_hex(32)
_ALGO = "HS256"


def _now() -> datetime:
    return datetime.now(timezone.utc)


def hash_password(password: str) -> str:
    # bcrypt adds its own random salt and is deliberately slow, which is exactly
    # what you want for passwords (unlike SHA-256, which is built to be fast)
    return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")


def verify_password(password: str, password_hash: str) -> bool:
    try:
        return bcrypt.checkpw(password.encode("utf-8"), password_hash.encode("utf-8"))
    except ValueError:
        return False


def valid_roles() -> list[str]:
    return list(get_config()["roles"].keys())


def create_user(username: str, password: str, role: str) -> tuple[bool, str]:
    username = username.strip().lower()
    if not username or len(password) < 8:
        return False, "Username is required and the password must be at least 8 characters."
    if role not in valid_roles():
        return False, f"Unknown role '{role}'."
    if fetch_one("SELECT id FROM users WHERE username = ?", (username,)):
        return False, "That username already exists."
    execute(
        "INSERT INTO users (username, password_hash, role, created_at) VALUES (?, ?, ?, ?)",
        (username, hash_password(password), role, now_iso()),
    )
    return True, f"User '{username}' created as {role}."


def seed_demo_users() -> None:
    # only runs on an empty database, so it never overwrites real accounts.
    # On Streamlit Cloud the db can be wiped on restart - this puts the demo users back.
    if fetch_one("SELECT COUNT(*) AS n FROM users")["n"] > 0:
        return
    admin_pw = get_secret("DEMO_ADMIN_PASSWORD", "Admin@123")
    user_pw = get_secret("DEMO_USER_PASSWORD", "User@123")
    for username, role, pw in [
        ("admin", "Admin", admin_pw),
        ("hr", "HR", user_pw),
        ("auditor", "Auditor", user_pw),
        ("employee", "Employee", user_pw),
    ]:
        create_user(username, pw, role)


def _is_locked(user: dict) -> datetime | None:
    if not user.get("locked_until"):
        return None
    until = datetime.fromisoformat(user["locked_until"])
    return until if until > _now() else None


def lock_user(username: str, minutes: int) -> str:
    until = (_now() + timedelta(minutes=minutes)).isoformat(timespec="seconds")
    execute("UPDATE users SET locked_until = ?, failed_attempts = 0 WHERE username = ?", (until, username))
    return until


def unlock_user(username: str) -> None:
    execute("UPDATE users SET locked_until = NULL, failed_attempts = 0 WHERE username = ?", (username,))


def login(username: str, password: str) -> dict:
    cfg = get_config()["auth"]
    username = (username or "").strip().lower()
    user = fetch_one("SELECT * FROM users WHERE username = ?", (username,))

    # same message whether the user doesn't exist or the password is wrong,
    # so nobody can use the login form to find out which usernames are real
    if not user:
        return {"ok": False, "error": GENERIC_LOGIN_ERROR}

    locked = _is_locked(user)
    if locked:
        return {"ok": False, "error": f"This account is locked until {locked.strftime('%H:%M')} UTC."}

    if not verify_password(password or "", user["password_hash"]):
        attempts = user["failed_attempts"] + 1
        if attempts >= cfg["max_failed_logins"]:
            lock_user(username, cfg["login_lock_minutes"])
            return {"ok": False, "error": f"Too many failed attempts. Account locked for {cfg['login_lock_minutes']} minutes."}
        execute("UPDATE users SET failed_attempts = ? WHERE username = ?", (attempts, username))
        return {"ok": False, "error": GENERIC_LOGIN_ERROR}

    # good password -> clear the counter and hand out a signed, short-lived token
    execute("UPDATE users SET failed_attempts = 0 WHERE username = ?", (username,))
    issued = _now()
    token = jwt.encode(
        {"sub": username, "role": user["role"], "iat": issued, "exp": issued + timedelta(minutes=cfg["token_minutes"])},
        _JWT_SECRET,
        algorithm=_ALGO,
    )
    return {"ok": True, "token": token, "username": username, "role": user["role"]}


def current_user(token: str | None) -> dict | None:
    # called on every page load: the role always comes from the signed token,
    # never from anything the browser sends, so it can't be faked
    if not token:
        return None
    try:
        payload = jwt.decode(token, _JWT_SECRET, algorithms=[_ALGO])
    except jwt.PyJWTError:   # expired, tampered with, or signed with a different key
        return None
    user = fetch_one("SELECT username, role, locked_until FROM users WHERE username = ?", (payload["sub"],))
    if not user or _is_locked(user):
        # a lock applied mid-session (e.g. after repeated policy violations) kicks the user out right away
        return None
    return {"username": user["username"], "role": user["role"], "expires": payload["exp"]}


def list_users() -> list[dict]:
    return fetch_all("SELECT username, role, failed_attempts, locked_until, created_at FROM users ORDER BY username")


if __name__ == "__main__":
    from src.db import init_db

    init_db()
    seed_demo_users()
    for u in list_users():
        print(u)
    print("\nLogin test (employee):", {k: v for k, v in login("employee", get_secret("DEMO_USER_PASSWORD", "User@123")).items() if k != "token"})
