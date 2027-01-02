# Must-Do Projects

Complete the six **Core** projects in order. The remaining projects, 7–40, are **Optional extensions**; choose the ones that match your goals.

Starter folders for all six core projects: [projects/README.md](projects/README.md).

- [**Core — projects 1–6**](#core--projects-16)
- [**Optional extensions — projects 7–40**](#optional-extensions--projects-740)

## Recommended next 3 (after the core six)

If you want to continue without scanning the full optional list, do these first:

1. **[8. Qdrant RAG API with a Job Queue](#8-qdrant-rag-api-with-a-job-queue)** — async indexing and serving.
2. **[32. Corrective & Adaptive RAG in LangGraph](#32-corrective--adaptive-rag-in-langgraph)** — grade → rewrite → retrieve loop.
3. **[40. Sales-Analyst Text-to-SQL Assistant](#40-sales-analyst-text-to-sql-assistant)** — safer, measured text-to-SQL that extends project 5.

These cover async serving, agentic RAG, and structured-data agents. Everything else is optional.

## Evaluation habit

Every RAG-related project, **core or optional**, needs a golden set of **10–20 question/answer items** with relevant document ids and at least **one recorded metric** (Hit@3 or faithfulness/groundedness) before it is marked done. Use the [golden-set template](projects/_shared/golden_template.jsonl) and extend it to 10–20 items, then reuse [projects/_shared/eval_utils.py](projects/_shared/eval_utils.py). The working reference is [project 3](projects/03-document-qa-rag/README.md#evaluate).

## Core — projects 1–6

Do these six projects first. Each has a self-contained starter folder.

**Flagship:** Project 3 (Document Q&A / RAG) is the most complete core project and the best reference for hybrid retrieval, citations, evaluation, and serving.
