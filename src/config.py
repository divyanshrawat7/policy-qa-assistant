"""Loads config.yaml and .env once, so every module reads settings the same way."""

import os
from functools import lru_cache
from pathlib import Path

import yaml
from dotenv import load_dotenv

# project root = the folder that contains config.yaml (one level above src/)
ROOT = Path(__file__).resolve().parents[1]

# pull secrets from .env into environment variables (does nothing if .env is missing,
# which is what we want on Streamlit Cloud where secrets come from the dashboard)
load_dotenv(ROOT / ".env")


@lru_cache(maxsize=1)
def get_config() -> dict:
    # read the yaml only once and reuse it everywhere
    with open(ROOT / "config.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_secret(name: str, default: str | None = None) -> str | None:
    # local runs: .env (loaded above) puts values into environment variables.
    # Streamlit Cloud: values live in the app's Secrets; we read st.secrets directly
    # in case they weren't copied into the environment.
    value = os.getenv(name)
    if value:
        return value
    try:
        import streamlit as st
        value = st.secrets.get(name)
    except Exception:
        value = None
    return value if value else default


def project_path(relative: str) -> Path:
    # turn a path from config.yaml into an absolute path, so it works
    # no matter which folder the app is started from
    return ROOT / relative


def allowed_visibility(role: str) -> list[str]:
    # unknown roles fall back to the most limited access - safer than guessing
    cfg = get_config()
    level = cfg["roles"].get(role, "public")
    return cfg["access_levels"][level]


def access_level(role: str) -> str:
    return get_config()["roles"].get(role, "public")
