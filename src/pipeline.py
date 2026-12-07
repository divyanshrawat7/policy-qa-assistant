"""The full question-answering chain, wired together with LangChain runnables.

Right now: retrieve -> evidence gate -> answer or abstain.
Later stages slot in guards, version checks, citation checks and audit logging as extra steps.
"""

from langchain_core.runnables import RunnableBranch, RunnableLambda, RunnablePassthrough

from src.generation import abstain, generate_answer, is_weak_evidence
from src.ingestion import ingest_folder
from src.retrieval import PolicyRetriever


def build_pipeline(retriever: PolicyRetriever, mode: str = "hybrid_rerank"):
    # each step adds its result to one shared dict, so later steps (and the audit log)
    # can see everything that happened along the way
    return (
        RunnablePassthrough.assign(retrieval=retriever.as_runnable(mode))
        | RunnableBranch(
            (is_weak_evidence, RunnableLambda(abstain)),   # weak evidence -> polite "not found", no LLM call
            RunnableLambda(generate_answer),               # otherwise -> grounded Gemini answer
        )
    )


def load_system(mode: str = "hybrid_rerank"):
    # handy one-liner for the app and the evaluation script
    chunks, report = ingest_folder()
    retriever = PolicyRetriever(chunks)
    return build_pipeline(retriever, mode), retriever, report


if __name__ == "__main__":
    from datetime import date

    pipeline, _, _ = load_system()
    tests = [
        ("When must travel expense claims be submitted?", "Employee", None),
        ("How many remote days can I take during the festive season?", "Employee", None),
        ("How many remote days can I take during the festive season?", "Employee", date(2026, 12, 18)),
        ("What is the company bonus policy?", "Employee", None),
        ("Are policy exceptions automatically approved?", "Employee", None),
    ]
    for q, role, as_of in tests:
        out = pipeline.invoke({"question": q, "role": role, "as_of": as_of})
        print(f"\nQ [{role}{', as of ' + str(as_of) if as_of else ''}]: {q}")
        print(f"Status: {out['status']}  | top score: {out['retrieval']['top_score']}  | model: {out['model']}")
        print("A:", out["answer"])
