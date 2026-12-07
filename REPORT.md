# REPORT: Policy Document Q&A and Compliance Evidence Assistant

**(1) Summary of approach.** A document-grounded assistant for synthetic Northwind Technologies policies. Policies are split into one chunk per section with version, status, visibility and validity-date metadata. Questions pass an input guard (restricted topics, prompt injection), then hybrid retrieval (BM25 + FAISS, RRF fusion, cross-encoder rerank) on an index limited to the user's access level. Expired policies are excluded at question time, older versions are flagged, weak evidence abstains before any LLM call, and Gemini answers only from retrieved passages with validated citations. Every query is audited.

**(2) Tools, models, libraries.** Python, LangChain (LCEL, RunnableLambda), FAISS, rank-bm25, all-MiniLM-L6-v2, ms-marco-MiniLM-L-6-v2 cross-encoder, Gemini 2.5 Flash with Flash-Lite fallback, PyMuPDF, docx2txt, Streamlit, SQLite, bcrypt, PyJWT.

**(3) Constraints.** One-day build; free-tier API limits; synthetic data only; CPU-only models.

**(4) Assumptions.** Policies carry a metadata header; "Section N:" headings mark clauses; a role selector at login stands in for enterprise SSO.

**(5) Top 5 design decisions.** (a) Separate index per access level, so restricted text is never retrieved. (b) Expiry checked at query time, no re-indexing. (c) Score-based evidence gate before the LLM. (d) Citation validator marks unsupported answers Partial. (e) Graded enforcement (log, warn, lock) with human review.

**(6) AI-assistant support.** Claude generated first drafts of modules; each owner reviewed them line by line, tested them locally, and tuned thresholds and weights from evaluation results. _(add specifics)_

**(7) Prior work referred to.** Team member's earlier hybrid-RAG project (ResearchForge++); LangChain and Streamlit documentation.

**(8) Failed attempts.** gemini-3.8-flash timed out (504), so we switched to 2.5 Flash. The model copied the template word "Page" into citations, so the prompt now copies exact labels. Showing all top-5 sources confused readers, so only sources above the threshold are shown. _(add more)_

**Results.** _(paste the Config A vs B summary from eval/summary.json)_
