# Must-do project starters

Build the six core projects in order. Projects 7–40 are optional extensions. See [MUST-DO-PROJECTS.md](../MUST-DO-PROJECTS.md) for the full list.

Install the project dependencies and run all project tests from the repository root:

```bash
uv sync --extra projects
uv run --extra projects pytest projects -p no:cacheprovider --disable-warnings
```

## Recommended next 3 (after the core six)

If you want to keep going without scanning the full optional list, do these first:

1. **[8. Qdrant RAG API with a Job Queue](../MUST-DO-PROJECTS.md#8-qdrant-rag-api-with-a-job-queue)** — moves RAG from a script to an async API with background indexing.
2. **[32. Corrective & Adaptive RAG in LangGraph](../MUST-DO-PROJECTS.md#32-corrective--adaptive-rag-in-langgraph)** — adds the grade → rewrite → retrieve loop used in production agentic RAG.
3. **[40. Sales-Analyst Text-to-SQL Assistant](../MUST-DO-PROJECTS.md#40-sales-analyst-text-to-sql-assistant)** — extends project 5 with safer, measured text-to-SQL (useful for interviews).

These three cover async serving, agentic RAG, and safe structured-data agents. Everything else is optional.

## Core — projects 1–6

| Project | Folder | Offline run |
|---------|--------|-------------|
| 1. Stateful chatbot with memory | [01-stateful-chatbot-with-memory](01-stateful-chatbot-with-memory/README.md) | `uv run --extra projects python projects/01-stateful-chatbot-with-memory/chatbot.py` |
| 2. LangGraph tool-calling agent | [02-langgraph-tool-calling-agent](02-langgraph-tool-calling-agent/README.md) | `uv run --extra projects python projects/02-langgraph-tool-calling-agent/tool_agent.py` |
| 3. Document Q&A / RAG | [03-document-qa-rag](03-document-qa-rag/README.md) | `uv run --extra projects python projects/03-document-qa-rag/rag.py` |
| 4. LangGraph vector store routing | [04-vector-store-routing](04-vector-store-routing/README.md) | `uv run --extra projects python projects/04-vector-store-routing/router_agent.py` |
| 5. Chat with SQL | [05-chat-with-sql](05-chat-with-sql/README.md) | `uv run --extra projects python projects/05-chat-with-sql/sql_agent.py` |
| 6. CrewAI researcher and writer | [06-crewai-researcher-writer](06-crewai-researcher-writer/README.md) | `uv run --extra projects python projects/06-crewai-researcher-writer/crew_app.py` |

**Flagship project:** Project 3 is the most complete core project (hybrid retrieval, citations, FastAPI, Docker, and a recorded offline evaluation). Use it as the reference pattern for other RAG work.

## Shared evaluation tools

- [eval_utils.py](_shared/eval_utils.py) — Hit@K, MRR and a lexical groundedness check.
- [golden_template.jsonl](_shared/golden_template.jsonl) — template for a golden set.
- Every RAG-related project, core or optional, needs a [10–20 item golden set and at least one recorded metric](../MUST-DO-PROJECTS.md#evaluation-habit).

## Optional extensions — projects 7–40

| Project | RAG evaluation |
|---|---|
| [7. CoT Tool-Calling Agent from Scratch (Weather Agent)](../MUST-DO-PROJECTS.md#7-cot-tool-calling-agent-from-scratch-weather-agent) | — |
| [8. Qdrant RAG API with a Job Queue](../MUST-DO-PROJECTS.md#8-qdrant-rag-api-with-a-job-queue) | 10–20 golden items + Hit@3 or faithfulness |
| [9. LangGraph Chatbot with MongoDB Checkpointing](../MUST-DO-PROJECTS.md#9-langgraph-chatbot-with-mongodb-checkpointing) | — |
| [10. Long-Term Memory Agent (mem0)](../MUST-DO-PROJECTS.md#10-long-term-memory-agent-mem0) | — |
| [11. Voice Agent (STT → LLM → TTS)](../MUST-DO-PROJECTS.md#11-voice-agent-stt--llm--tts) | — |
| [12. Local LLM API with Ollama + FastAPI](../MUST-DO-PROJECTS.md#12-local-llm-api-with-ollama--fastapi) | — |
| [13. Custom Chatbot for Any Website](../MUST-DO-PROJECTS.md#13-custom-chatbot-for-any-website) | 10–20 golden items + Hit@3 or faithfulness |
| [14. Interview Question Creator (PDF → Q&A CSV)](../MUST-DO-PROJECTS.md#14-interview-question-creator-pdf--qa-csv) | — |
| [15. Chainlit OrderBot](../MUST-DO-PROJECTS.md#15-chainlit-orderbot) | — |
| [16. Financial News Analysis with LlamaIndex](../MUST-DO-PROJECTS.md#16-financial-news-analysis-with-llamaindex) | 10–20 golden items + Hit@3 or faithfulness |
| [17. QLoRA Fine-Tuning of an Open Chat Model](../MUST-DO-PROJECTS.md#17-qlora-fine-tuning-of-an-open-chat-model) | — |
| [18. Spot-the-Bug Drill](../MUST-DO-PROJECTS.md#18-spot-the-bug-drill) | — |
| [19. Retrieval Quality Tuning](../MUST-DO-PROJECTS.md#19-retrieval-quality-tuning) | 10–20 golden items + Hit@3 or faithfulness |
| [20. Architecture Decision Write-up](../MUST-DO-PROJECTS.md#20-architecture-decision-write-up) | 10–20 golden items + Hit@3 or faithfulness |
| [21. Extend a Starter Template](../MUST-DO-PROJECTS.md#21-extend-a-starter-template) | — |
| [22. Fix-the-Reference Rebuild](../MUST-DO-PROJECTS.md#22-fix-the-reference-rebuild) | — |
| [23. Timed Mock Interview](../MUST-DO-PROJECTS.md#23-timed-mock-interview) | — |
| [24. LCEL Chain & Ingestion Pipeline](../MUST-DO-PROJECTS.md#24-lcel-chain--ingestion-pipeline) | 10–20 golden items + Hit@3 or faithfulness |
| [25. Multi-Source Research RAG](../MUST-DO-PROJECTS.md#25-multi-source-research-rag) | 10–20 golden items + Hit@3 or faithfulness |
| [26. Local RAG with Ollama](../MUST-DO-PROJECTS.md#26-local-rag-with-ollama) | 10–20 golden items + Hit@3 or faithfulness |
| [27. Support Agent with `create_agent`](../MUST-DO-PROJECTS.md#27-support-agent-with-create_agent) | — |
| [28. Approval-Gated & Hardened Agent](../MUST-DO-PROJECTS.md#28-approval-gated--hardened-agent) | — |
| [29. Deep Research Agent](../MUST-DO-PROJECTS.md#29-deep-research-agent) | — |
| [30. LangChain Interview & Debugging Drill](../MUST-DO-PROJECTS.md#30-langchain-interview--debugging-drill) | — |
| [31. Multi-Format Ingestion Pipeline](../MUST-DO-PROJECTS.md#31-multi-format-ingestion-pipeline) | 10–20 golden items + Hit@3 or faithfulness |
| [32. Corrective & Adaptive RAG in LangGraph](../MUST-DO-PROJECTS.md#32-corrective--adaptive-rag-in-langgraph) | 10–20 golden items + Hit@3 or faithfulness |
| [33. Reflective & Iterative RAG](../MUST-DO-PROJECTS.md#33-reflective--iterative-rag) | 10–20 golden items + Hit@3 or faithfulness |
| [34. Semantic Cache + RAG](../MUST-DO-PROJECTS.md#34-semantic-cache--rag) | 10–20 golden items + Hit@3 or faithfulness |
| [35. Multimodal PDF RAG](../MUST-DO-PROJECTS.md#35-multimodal-pdf-rag) | 10–20 golden items + Hit@3 or faithfulness |
| [36. LangSmith RAG Evaluation](../MUST-DO-PROJECTS.md#36-langsmith-rag-evaluation) | 10–20 golden items + Hit@3 or faithfulness |
| [37. RAG Bootcamp Interview Drill](../MUST-DO-PROJECTS.md#37-rag-bootcamp-interview-drill) | — |
| [38. Multimodal RAG Capstone (Local Qdrant)](../MUST-DO-PROJECTS.md#38-multimodal-rag-capstone-local-qdrant) | 10–20 golden items + Hit@3 or faithfulness |
| [39. Staged Fine-Tuning, Memory RAG and Evaluation](../MUST-DO-PROJECTS.md#39-staged-fine-tuning-memory-rag-and-evaluation) | 10–20 golden items + Hit@3 or faithfulness |
| [40. Sales-Analyst Text-to-SQL Assistant](../MUST-DO-PROJECTS.md#40-sales-analyst-text-to-sql-assistant) | 20–30 labelled questions + execution accuracy (extends project 5) |
