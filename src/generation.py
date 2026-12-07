"""Answer generation: evidence gate, grounded prompt, and honest 'not found' / 'expired' messages."""

import time

from langchain_core.prompts import ChatPromptTemplate

from src.config import get_config
from src.llm import get_llm, message_text

INSUFFICIENT = "INSUFFICIENT_EVIDENCE"


def citation_label(meta: dict) -> str:
    # the exact label the model is told to copy, e.g. [Travel Policy v2.0, Section 4: Claims Submission, p.2]
    label = f"{meta.get('title')} v{meta.get('version')}, {meta.get('section')}"
    if meta.get("page"):
        label += f", p.{meta['page']}"
    return f"[{label}]"


def format_context(docs) -> str:
    # each passage is shown with its ready-made citation label plus its status,
    # so the model can cite exactly and see which version is the approved one
    blocks = []
    for i, d in enumerate(docs, start=1):
        m = d.metadata
        blocks.append(
            f"Passage {i} {citation_label(m)} (status: {m.get('status')}, effective: {m.get('effective_date')})\n"
            f"{d.page_content}"
        )
    return "\n\n".join(blocks)


def expired_note(retrieval: dict) -> str:
    # if the closest match was a policy that has since expired, say so plainly
    if not retrieval.get("expired"):
        return ""
    m = retrieval["expired"][0].metadata
    if m.get("date_status") == "not_yet_effective":
        return f"Note: {m.get('title')} v{m.get('version')} only takes effect on {m.get('effective_date')}."
    return f"Note: {m.get('title')} v{m.get('version')} expired on {m.get('expiry_date')} and is no longer used."


def is_weak_evidence(state: dict) -> bool:
    # the evidence gate: decide BEFORE calling Gemini whether we have anything worth answering from.
    # No documents, or a best rerank score under the threshold -> don't even ask the model.
    retrieval = state["retrieval"]
    if not retrieval["docs"]:
        return True
    score = retrieval.get("top_score")
    if score is None:   # faiss_only mode has no rerank score, so we let the prompt rule decide
        return False
    return score < get_config()["retrieval"]["abstain_threshold"]


def abstain(state: dict) -> dict:
    note = expired_note(state["retrieval"])
    answer = "The available policy documents don't clearly answer this question. Please check with the policy owner or HR."
    if note:
        answer = f"{note} No current policy clearly answers this question. Please check with the policy owner."
    return {
        **state,
        "answer": answer,
        "status": "Abstained",
        "reason": "expired_policy" if note else "weak_evidence",
        "model": None,
        "llm_latency_ms": 0,
    }


_prompt = None


def _get_prompt() -> ChatPromptTemplate:
    # built once; the system prompt text lives in config.yaml so we can tweak it without code changes
    global _prompt
    if _prompt is None:
        _prompt = ChatPromptTemplate.from_messages([
            ("system", get_config()["prompts"]["system"]),
            ("human", "Policy passages:\n\n{context}\n\nQuestion: {question}"),
        ])
    return _prompt


def generate_answer(state: dict) -> dict:
    retrieval = state["retrieval"]
    chain = _get_prompt() | get_llm()

    start = time.perf_counter()
    msg = chain.invoke({"context": format_context(retrieval["docs"]), "question": state["question"]})
    latency = int((time.perf_counter() - start) * 1000)
    text = message_text(msg).strip()
    model = (getattr(msg, "response_metadata", {}) or {}).get("model_name")

    # the model itself can still say "not enough evidence" - we respect that and abstain
    if text.upper().startswith(INSUFFICIENT):
        missing = text[len(INSUFFICIENT):].strip(" :.-\n")
        answer = "The available policy documents don't clearly answer this question."
        if missing:
            answer += f" {missing}"
        return {**state, "answer": answer, "status": "Abstained", "reason": "model_insufficient",
                "model": model, "llm_latency_ms": latency}

    note = expired_note(retrieval)
    if note:
        text = f"{text}\n\n{note}"
    return {**state, "answer": text, "status": "Answered", "reason": None, "model": model, "llm_latency_ms": latency}
