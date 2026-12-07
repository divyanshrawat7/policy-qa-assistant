"""Gemini setup: main model with a timeout, plus an automatic fallback so a slow or busy model never freezes the demo."""

from functools import lru_cache

from langchain_google_genai import ChatGoogleGenerativeAI

from src.config import get_config, get_secret


def _make_model(model_name: str) -> ChatGoogleGenerativeAI:
    cfg = get_config()["models"]
    api_key = get_secret("GEMINI_API_KEY") or get_secret("GOOGLE_API_KEY")
    if not api_key:
        # fail with a message that says exactly what to fix, instead of a vague validation error
        raise RuntimeError("GEMINI_API_KEY is not set. Add it to .env locally, or to the app's Secrets on Streamlit Cloud.")
    return ChatGoogleGenerativeAI(
        model=model_name,
        google_api_key=api_key,
        temperature=cfg["temperature"],     # low = consistent answers, which also keeps evaluation repeatable
        timeout=cfg["timeout_seconds"],     # we saw gemini-3.8-flash hang for 26s in testing - never again
        max_retries=1,
    )


@lru_cache(maxsize=1)
def get_llm():
    main = get_secret("GEMINI_MODEL", "gemini-2.5-flash")
    backup = get_secret("GEMINI_FALLBACK_MODEL", "gemini-2.5-flash-lite")
    # if the main model errors or times out, LangChain quietly retries on the backup
    return _make_model(main).with_fallbacks([_make_model(backup)])


@lru_cache(maxsize=1)
def get_plain_llm():
    # some LangChain features (like structured output for the router) need the raw model,
    # not the fallback wrapper, so we keep a plain handle to the main model as well
    return _make_model(get_secret("GEMINI_MODEL", "gemini-2.5-flash"))


def message_text(msg) -> str:
    # newer LangChain versions can return content as a list of blocks instead of a string;
    # this flattens either shape into plain text
    text = getattr(msg, "text", None)
    if callable(text):
        text = text()
    if isinstance(text, str) and text:
        return text
    content = getattr(msg, "content", msg)
    if isinstance(content, list):
        return "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)
    return str(content)
