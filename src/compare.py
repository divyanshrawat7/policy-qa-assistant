"""Clause comparison (FR-05) and a small router that spots "compare" questions.

Owner: Rajesh
"""

import re

from langchain_core.prompts import ChatPromptTemplate

from src.config import allowed_visibility, get_config
from src.generation import citation_label
from src.llm import get_llm, message_text

# words that usually mean "put two things side by side" rather than "answer one question"
COMPARE_RE = re.compile(r"\b(compare|comparison|difference|differences|differ|vs\.?|versus|changed between|what changed)\b",
                        re.IGNORECASE)


def route(question: str) -> str:
    # deliberately rule-based: predictable, free, and easy to explain. The Compare tab
    # covers anything this misses, because there the user picks the two sections directly.
    return "compare" if COMPARE_RE.search(question or "") else "ask"


def comparable_sections(chunks, role: str) -> list[dict]:
    # what the Compare tab's dropdowns offer: only sections this role is allowed to see
    visible = allowed_visibility(role)
    options = []
    for c in chunks:
        m = c.metadata
        if m.get("visibility", "All") in visible:
            options.append({"chunk_id": m["chunk_id"], "label": f"{m['title']} v{m['version']} ({m['status']}) - {m['section']}"})
    return sorted(options, key=lambda o: o["label"])


def compare_sections(chunks, chunk_id_a: str, chunk_id_b: str, role: str) -> dict:
    by_id = {c.metadata["chunk_id"]: c for c in chunks}
    if chunk_id_a == chunk_id_b:
        return {"ok": False, "error": "Pick two different sections to compare."}
    a, b = by_id.get(chunk_id_a), by_id.get(chunk_id_b)
    if not a or not b:
        return {"ok": False, "error": "One of the selected sections was not found."}

    # the same access rule as normal questions: never compare text this role can't see
    visible = allowed_visibility(role)
    if a.metadata.get("visibility", "All") not in visible or b.metadata.get("visibility", "All") not in visible:
        return {"ok": False, "error": "You don't have access to one of these sections."}

    prompt = ChatPromptTemplate.from_messages([
        ("system", get_config()["prompts"]["compare"]),
        ("human", "Passage A {label_a}:\n{text_a}\n\nPassage B {label_b}:\n{text_b}"),
    ])
    msg = (prompt | get_llm()).invoke({
        "label_a": citation_label(a.metadata), "text_a": a.page_content.split(" | ", 2)[-1],
        "label_b": citation_label(b.metadata), "text_b": b.page_content.split(" | ", 2)[-1],
    })
    return {
        "ok": True,
        "table": message_text(msg).strip(),
        "citations": [citation_label(a.metadata), citation_label(b.metadata)],
        "sources": [a, b],
    }


if __name__ == "__main__":
    from src.ingestion import ingest_folder

    chunks, _ = ingest_folder()
    for q in ["Compare travel v1 and v2 claim deadlines", "When must travel claims be submitted?"]:
        print(f"route({q!r}) -> {route(q)}")
    result = compare_sections(chunks, "travel_policy_v1__section_4", "travel_policy_v2__section_4", "Employee")
    print("\n", result.get("table") or result.get("error"))
    print("\nEmployee comparing an HR-only section:",
          compare_sections(chunks, "travel_policy_v2__section_4", "hr_disciplinary_procedure__section_3", "Employee")["error"])
