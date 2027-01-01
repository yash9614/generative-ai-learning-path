# Progress checklist

Tick an item when you can explain it and have run the linked example. Details for each stage are in the [docs index](docs/INDEX.md).

## Stage 01 — Foundations
- [ ] Explain tokens, embeddings and attention.
- [ ] Call a chat model and read the response.
- [ ] Read [Responses API vs Chat Completions](01-Foundations/OPENAI-RESPONSES-API-VS-CHAT-COMPLETIONS.md).

## Stage 02 — LangChain basics
- [ ] Build a prompt and an LCEL chain.
- [ ] Run [chatbots with memory](02-LangChain-Basics/chatbots-with-memory.ipynb) or the [project 1 starter](projects/01-stateful-chatbot-with-memory/README.md).

## Stage 03 — RAG systems
- [ ] Build a basic RAG pipeline.
- [ ] Run the [hybrid RAG example](examples/hybrid-rag/README.md).
- [ ] Compare retrieval with Hit@K and MRR on a small question set.

## Stage 04 — Agents and LangGraph
- [ ] Build a graph with state, nodes and edges.
- [ ] Run the [LangGraph approval agent](examples/langgraph-hitl-agent/README.md).
- [ ] Explain when this repo is the introduction and [agentic-ai-learning-path](https://github.com/yash9614/agentic-ai-learning-path) is the deeper LangGraph and MCP source.

## Stage 05 — Advanced projects
- [ ] Serve one app behind an API.
- [ ] Read the [EU AI Act essentials](05-Advanced-Projects/EU-AI-ACT-ESSENTIALS-FOR-GENAI.md).

## Stage 06 — Fine-tuning
- [ ] Run a Hugging Face pipeline.
- [ ] Explain LoRA and QLoRA trade-offs.

## Projects — Core (1–6)

For each project, complete the Definition of Done in its README and record at least one measured result.

- [ ] [Stateful chatbot with memory](projects/01-stateful-chatbot-with-memory/README.md) — run offline, pass tests, record results and save a screenshot.
- [ ] [LangGraph tool-calling agent](projects/02-langgraph-tool-calling-agent/README.md) — run offline, pass tests, record results and save a screenshot.
- [ ] [Document Q&A / RAG](projects/03-document-qa-rag/README.md) — run offline and run its RAG evaluation, pass tests, record results and save a screenshot.
- [ ] [LangGraph vector store routing](projects/04-vector-store-routing/README.md) — run offline, pass tests, record results and save a screenshot.
- [ ] [Chat with SQL](projects/05-chat-with-sql/README.md) — run offline, pass tests, record results and save a screenshot.
- [ ] [CrewAI researcher and writer](projects/06-crewai-researcher-writer/README.md) — run offline, pass tests, record results and save a screenshot.

## Projects — Optional extensions (7–39)

- [ ] Choose and complete an [optional extension](projects/README.md#optional-extensions--projects-739).
- [ ] For every RAG-related extension, create a 10–20 item golden set and record Hit@3 or faithfulness.
- [ ] For extensions with uploads, SQL or multiple users, follow the "Safe by default" guidance.
