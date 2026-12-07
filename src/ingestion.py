"""Ingestion: read PDF/DOCX/TXT policies, pull out the header metadata and cut them into one chunk per section."""

import re
from pathlib import Path

from langchain_community.document_loaders import Docx2txtLoader, PyMuPDFLoader, TextLoader
from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import get_config, project_path

SUPPORTED = {".pdf", ".docx", ".txt"}

# header line name (lower case) -> the metadata key we store it under
HEADER_KEYS = {
    "title": "title",
    "version": "version",
    "effective date": "effective_date",
    "expiry date": "expiry_date",
    "status": "status",
    "visibility": "visibility",
    "policy owner": "owner",
}

# a section heading looks like "Section 4: Claims Submission" sitting on its own line
SECTION_RE = re.compile(r"^\s*(Section\s+\d+\s*:.*)$", re.IGNORECASE | re.MULTILINE)

_cfg = get_config()["chunking"]
MAX_SECTION_CHARS = _cfg["max_section_chars"]
splitter = RecursiveCharacterTextSplitter(chunk_size=MAX_SECTION_CHARS, chunk_overlap=_cfg["overlap_chars"])


def load_file(path: str) -> dict:
    p = Path(path)
    ext = p.suffix.lower()

    if ext == ".pdf":
        # PyMuPDF gives us one Document per page - we keep the page number for citations.
        # It counts from 0, people count from 1, hence the +1.
        pages = PyMuPDFLoader(str(p)).load()
        page_texts = [(d.metadata.get("page", i) + 1, d.page_content) for i, d in enumerate(pages)]
    elif ext == ".docx":
        # Word files don't have fixed pages, so we cite them by section only
        page_texts = [(None, Docx2txtLoader(str(p)).load()[0].page_content)]
    elif ext == ".txt":
        page_texts = [(None, TextLoader(str(p), encoding="utf-8", autodetect_encoding=True).load()[0].page_content)]
    else:
        raise ValueError(f"Unsupported file type: {ext}")

    return {"file": p.name, "file_type": ext[1:], "pages": page_texts}


def parse_header(text: str) -> dict:
    meta = {}
    for line in text.splitlines():
        if ":" not in line:
            continue
        # split on the first colon only, so values like times don't get chopped
        key, value = line.split(":", 1)
        field = HEADER_KEYS.get(key.strip().lower())
        if field and field not in meta:
            meta[field] = value.strip()
    return meta


def parse_header_and_sections(loaded: dict) -> list[Document]:
    first_text = loaded["pages"][0][1]
    first_section = SECTION_RE.search(first_text)

    # everything above the first "Section N:" line is treated as the header block
    header_text = first_text[: first_section.start()] if first_section else first_text
    meta = parse_header(header_text)

    # if a field is missing we say so honestly instead of guessing a value
    meta.setdefault("title", Path(loaded["file"]).stem)
    meta.setdefault("version", "unknown")
    meta.setdefault("status", "unknown")
    meta.setdefault("visibility", "All")
    meta.setdefault("effective_date", "unknown")
    meta.setdefault("expiry_date", "none")
    meta.setdefault("owner", "unknown")

    sections = []
    current = None
    for page_no, text in loaded["pages"]:
        matches = list(SECTION_RE.finditer(text))

        # text at the top of a new page (before any heading) still belongs
        # to the section that started on the previous page
        if current is not None:
            end = matches[0].start() if matches else len(text)
            current["body"] += "\n" + text[:end]

        for i, m in enumerate(matches):
            end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
            current = {"section": m.group(1).strip(), "page": page_no, "body": text[m.end():end]}
            sections.append(current)

    # no headings at all? keep the whole document as one chunk rather than dropping it
    if not sections:
        body = first_text[len(header_text):] if first_section else "\n".join(t for _, t in loaded["pages"])
        sections = [{"section": "Full document", "page": loaded["pages"][0][0], "body": body}]

    docs = []
    for s in sections:
        body = " ".join(s["body"].split())  # squash messy line breaks from PDFs
        if not body:
            continue

        sec_id = re.sub(r"\W+", "_", s["section"].split(":")[0]).strip("_").lower()
        metadata = {
            **meta,
            "source": loaded["file"],
            "file_type": loaded["file_type"],
            "section": s["section"],
            "chunk_id": f"{Path(loaded['file']).stem}__{sec_id}",
        }
        if s["page"] is not None:
            metadata["page"] = s["page"]

        # putting the title + section in front of the text helps search match
        # questions like "travel claim deadline" even if the section never says "travel"
        prefix = f"{meta['title']} v{meta['version']} | {s['section']} | "
        docs.append(Document(page_content=prefix + body, metadata=metadata))

    return docs


def split_long_sections(docs: list[Document]) -> list[Document]:
    result = []
    for d in docs:
        if len(d.page_content) <= MAX_SECTION_CHARS:
            result.append(d)
            continue
        # only really long sections get cut further; each piece keeps a unique id
        for i, part in enumerate(splitter.split_documents([d])):
            part.metadata["chunk_id"] = f"{d.metadata['chunk_id']}__part{i + 1}"
            result.append(part)
    return result


# the whole per-file process as one LangChain chain
ingest_file_chain = (
    RunnableLambda(load_file)
    | RunnableLambda(parse_header_and_sections)
    | RunnableLambda(split_long_sections)
)


def ingest_folder(folder: str | None = None) -> tuple[list[Document], list[dict]]:
    folder_path = Path(folder) if folder else project_path(get_config()["paths"]["policies_dir"])
    chunks, report = [], []

    for path in sorted(folder_path.iterdir()):
        if path.suffix.lower() not in SUPPORTED:
            report.append({"file": path.name, "status": "skipped", "detail": "unsupported file type"})
            continue
        try:
            file_chunks = ingest_file_chain.invoke(str(path))
            chunks.extend(file_chunks)
            report.append({"file": path.name, "status": "ok", "detail": f"{len(file_chunks)} chunks"})
        except Exception as e:
            # one broken file shouldn't stop the rest from loading
            report.append({"file": path.name, "status": "failed", "detail": str(e)})

    return chunks, report


if __name__ == "__main__":
    all_chunks, ingest_report = ingest_folder()
    for row in ingest_report:
        print(row)
    print(f"\nTotal chunks: {len(all_chunks)}")
    sample = next(c for c in all_chunks if c.metadata["chunk_id"].startswith("festive"))
    print("\nSample metadata:", sample.metadata)
