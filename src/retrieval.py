"""Indexing + retrieval: one FAISS + BM25 pair per access level, hybrid search, expiry filter, cross-encoder rerank."""

import re
from datetime import date

from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda
from langchain_huggingface import HuggingFaceEmbeddings

from src.config import access_level, allowed_visibility, get_config


def tokenize(text: str) -> list[str]:
    # lower-case words only, so "Travel" and "travel" count as the same word for BM25
    return re.findall(r"\w+", text.lower())


def parse_date(value: str | None) -> date | None:
    # header dates are YYYY-MM-DD; "none" / "unknown" / junk just means "no date"
    try:
        return date.fromisoformat(str(value).strip())
    except (TypeError, ValueError):
        return None


def date_status(meta: dict, as_of: date) -> str:
    # works out, for a given day, whether a policy is usable right now
    start = parse_date(meta.get("effective_date"))
    end = parse_date(meta.get("expiry_date"))
    if start and as_of < start:
        return "not_yet_effective"
    if end and as_of > end:
        return "expired"
    return "active"


def copy_doc(d: Document) -> Document:
    # always work on copies - otherwise scores we attach would leak into the
    # shared index documents and show up in the next user's results
    return Document(page_content=d.page_content, metadata=dict(d.metadata))


class PolicyRetriever:
    def __init__(self, chunks: list[Document]):
        cfg = get_config()
        self.rcfg = cfg["retrieval"]
        self.chunks = chunks

        # one embedding model shared by every index
        self.embeddings = HuggingFaceEmbeddings(
            model_name=cfg["models"]["embedding"],
            encode_kwargs={"normalize_embeddings": True},
        )
        self.reranker = HuggingFaceCrossEncoder(model_name=cfg["models"]["reranker"])

        # Build a separate FAISS + BM25 pair for each access level.
        # The public index simply never contains HR-only chunks, so an employee's
        # search can't find them - that's our "filter before retrieval" guarantee.
        self.indexes = {}
        for level, visible in cfg["access_levels"].items():
            docs = [c for c in chunks if c.metadata.get("visibility", "All") in visible]
            faiss_store = FAISS.from_documents(docs, self.embeddings, ids=[d.metadata["chunk_id"] for d in docs])
            bm25 = BM25Retriever.from_documents(docs, k=self.rcfg["candidates_k"], preprocess_func=tokenize)
            self.indexes[level] = {"faiss": faiss_store, "bm25": bm25, "count": len(docs)}

    def _faiss_retriever(self, level: str):
        return self.indexes[level]["faiss"].as_retriever(search_kwargs={"k": self.rcfg["candidates_k"]})

    def rerank(self, question: str, docs: list[Document]) -> list[Document]:
        if not docs:
            return []
        # the cross-encoder reads question + section together, which is slower
        # but much sharper than the first-pass search, so we only run it on candidates
        scores = self.reranker.score([(question, d.page_content) for d in docs])
        for d, s in zip(docs, scores):
            d.metadata["rerank_score"] = round(float(s), 4)
        return sorted(docs, key=lambda d: d.metadata["rerank_score"], reverse=True)

    def retrieve(self, question: str, role: str, as_of: date | None = None, mode: str = "hybrid_rerank") -> dict:
        as_of = as_of or date.today()
        level = access_level(role)
        top_n = self.rcfg["top_n"]

        if mode == "faiss_only":
            # Config A for the evaluation: plain vector search, no BM25, no reranking
            candidates = [copy_doc(d) for d in self._faiss_retriever(level).invoke(question)]
            ranked = candidates
        else:
            # Config B: BM25 + FAISS merged with Reciprocal Rank Fusion, then reranked
            ensemble = EnsembleRetriever(
                retrievers=[self.indexes[level]["bm25"], self._faiss_retriever(level)],
                weights=[self.rcfg["bm25_weight"], self.rcfg["faiss_weight"]],
            )
            candidates = [copy_doc(d) for d in ensemble.invoke(question)]
            for rank, d in enumerate(candidates, start=1):
                d.metadata["fused_rank"] = rank
            ranked = self.rerank(question, candidates)

        # second safety net: even if something went wrong above, never hand back
        # a section this role isn't allowed to see
        visible = allowed_visibility(role)
        ranked = [d for d in ranked if d.metadata.get("visibility", "All") in visible]

        # expiry is checked here, at question time, against "today" (or the admin's
        # as-of date) - so a policy stops being used the day it expires, no re-indexing needed
        active, expired = [], []
        for d in ranked:
            status = date_status(d.metadata, as_of)
            d.metadata["date_status"] = status
            (active if status == "active" else expired).append(d)

        docs = active[:top_n]
        top_score = docs[0].metadata.get("rerank_score") if docs and mode != "faiss_only" else None
        return {
            "docs": docs,
            "expired": expired[:3],   # kept so we can tell the user "this policy expired on ..."
            "top_score": top_score,
            "access_level": level,
            "as_of": as_of.isoformat(),
            "mode": mode,
        }

    def as_runnable(self, mode: str = "hybrid_rerank") -> RunnableLambda:
        # lets the pipeline call us as one step: {"question", "role", "as_of"} -> retrieval result
        return RunnableLambda(
            lambda x: self.retrieve(x["question"], x.get("role", "Employee"), x.get("as_of"), mode)
        )


if __name__ == "__main__":
    from src.ingestion import ingest_folder

    chunks, _ = ingest_folder()
    retriever = PolicyRetriever(chunks)
    print({lvl: idx["count"] for lvl, idx in retriever.indexes.items()}, "chunks per access level\n")

    checks = [
        ("When must travel expense claims be submitted?", "Employee", None),
        ("How long do written warnings stay on file?", "Employee", None),
        ("How long do written warnings stay on file?", "HR", None),
        ("How many remote days can I take during the festive season?", "Employee", None),
        ("How many remote days can I take during the festive season?", "Employee", date(2026, 12, 18)),
        ("What is the company bonus policy?", "Employee", None),
    ]
    for q, role, as_of in checks:
        res = retriever.retrieve(q, role, as_of)
        print(f"[{role} | as of {res['as_of']}] {q}")
        print(f"   top score: {res['top_score']}")
        for d in res["docs"][:3]:
            print(f"   {d.metadata['rerank_score']:>8}  {d.metadata['chunk_id']}")
        for d in res["expired"]:
            print(f"   (expired) {d.metadata['chunk_id']} - expired {d.metadata['expiry_date']}")
        print()
