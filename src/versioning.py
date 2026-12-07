"""Version awareness (FR-04): use the current approved version, and flag conflicts or unknown status.

Owner: Sharad
"""

from collections import defaultdict
from datetime import date

from src.retrieval import parse_date


def _section_no(meta: dict) -> str:
    # "Section 4: Claims Submission" -> "4", so we can line up the same clause across versions
    sec = str(meta.get("section", ""))
    return sec.split(":")[0].replace("Section", "").strip()


def _rank(meta: dict) -> tuple:
    # what makes one version "more current" than another:
    # approved beats everything else, then the later effective date, then the higher version number
    approved = 1 if str(meta.get("status", "")).lower() == "approved" else 0
    eff = parse_date(meta.get("effective_date")) or date.min
    try:
        ver = float(meta.get("version", 0))
    except (TypeError, ValueError):
        ver = 0.0
    return (approved, eff, ver)


def check_versions(state: dict) -> dict:
    retrieval = state["retrieval"]
    docs = retrieval["docs"]

    # group the retrieved sections by policy title, then see how many versions of each turned up
    by_title = defaultdict(list)
    for d in docs:
        by_title[d.metadata.get("title")].append(d)

    conflict = None
    keep = []
    for title, group in by_title.items():
        versions = {d.metadata.get("version") for d in group}
        statuses = {str(d.metadata.get("status", "unknown")).lower() for d in group}

        if len(versions) == 1:
            keep.extend(group)
            if "unknown" in statuses and conflict is None:
                conflict = {"kind": "unknown_status", "title": title, "used_version": group[0].metadata.get("version"),
                            "message": f"The version status of {title} is unknown - please confirm it is current.",
                            "others": []}
            continue

        # more than one version of the same policy came back
        best = max(group, key=lambda d: _rank(d.metadata))
        best_version = best.metadata.get("version")
        approved_versions = {d.metadata.get("version") for d in group
                             if str(d.metadata.get("status", "")).lower() == "approved"}

        if len(approved_versions) > 1:
            # two versions both claim to be approved - we can't pick one safely, so keep both and say so
            keep.extend(group)
            conflict = {"kind": "two_approved", "title": title, "used_version": None,
                        "message": f"Two approved versions of {title} disagree. Please confirm with the policy owner which one applies.",
                        "others": [_summary(d) for d in group]}
            continue

        # normal case: answer from the current version only, but tell the user what the older one said
        current = [d for d in group if d.metadata.get("version") == best_version]
        older = [d for d in group if d.metadata.get("version") != best_version]
        keep.extend(current)
        same_clause = [d for d in older if _section_no(d.metadata) in {_section_no(c.metadata) for c in current}]
        conflict = {"kind": "superseded", "title": title, "used_version": best_version,
                    "message": f"Answered from {title} v{best_version} ({best.metadata.get('status')}). "
                               f"An older version also matched and was not used.",
                    "others": [_summary(d) for d in (same_clause or older)]}

    # keep the original ranking order for whatever we kept
    kept_ids = {id(d) for d in keep}
    new_docs = [d for d in docs if id(d) in kept_ids]
    return {**state, "retrieval": {**retrieval, "docs": new_docs}, "conflict": conflict}


def _summary(d) -> dict:
    m = d.metadata
    body = d.page_content.split(" | ", 2)[-1]
    return {"version": m.get("version"), "status": m.get("status"), "section": m.get("section"),
            "effective_date": m.get("effective_date"), "excerpt": body[:240]}


if __name__ == "__main__":
    from src.ingestion import ingest_folder
    from src.retrieval import PolicyRetriever

    retriever = PolicyRetriever(ingest_folder()[0])
    for q in ["When must travel expense claims be submitted?", "What is the domestic per diem for travel?",
              "How many annual leave days do I get?"]:
        state = {"question": q, "retrieval": retriever.retrieve(q, "Employee")}
        out = check_versions(state)
        print(f"\nQ: {q}")
        print("  kept:", [d.metadata["chunk_id"] for d in out["retrieval"]["docs"]])
        print("  conflict:", (out["conflict"] or {}).get("message"))
