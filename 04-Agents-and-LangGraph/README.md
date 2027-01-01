# 04 - Agents and LangGraph

> **Canonical source:** this repo is the introduction to LangGraph. For deeper LangGraph work (durable checkpoints, human-in-the-loop patterns and agent workflows), use [agentic-ai-learning-path](https://github.com/yash9614/agentic-ai-learning-path). The notes here stay as the in-repo introduction.

Move from simple chains to **stateful agents** that can use tools and make decisions.

## Hands-on Practical Companions (Codebasics)

**[CODEBASICS-PRACTICAL-COMPANIONS.md](CODEBASICS-PRACTICAL-COMPANIONS.md)** — Progressive LangGraph crash course notebooks, CrewAI crash course, MCP exercise, and end-to-end project patterns (HR Assist, Travel Assistant, etc.) from [bode_casics_aigen](https://github.com/yash9614/bode_casics_aigen).

Adapted runnable examples live in [`examples/codebasics-companions/`](../examples/codebasics-companions/README.md) (simple graph, HITL approval, MCP server, HR Assist skeleton).

Work through the LangGraph crash course (especially notebooks 1–5 and the HITL example) as the hands-on track for this stage, then deepen with the notes below and the companion agentic path.

---

## Key Ideas

- Tools / function calling (OpenAI function calling + LangChain `@tool`)
- StateGraph, nodes, edges, conditional routing (`tools_condition`)
- ReAct-style loops
- Parallel nodes + reducers
- Subgraphs (as node or invoke)
- Human-in-the-loop (interrupts, parallel interrupts, tool interrupts)
- Checkpointers (InMemorySaver, SqliteSaver)
- Commands (`update` / `goto` / `resume`)
- Send / map-reduce, dynamic nodes
- Workflow patterns: prompt chaining, parallelization, routing, orchestrator-worker, evaluator-optimizer
- Multi-agent: supervisor, handoffs, deep agents
- Streaming modes (values, debug, checkpoint, tasks, messages)

## New: Full-Stack AI Agent Materials
Adapted from the `full-stack-ai-with-python` reference (`langraph_learn`, `weather_agent`, `mem_agent`):
- **[LANGGRAPH-WORKFLOWS-CHECKPOINTING.md](LANGGRAPH-WORKFLOWS-CHECKPOINTING.md)** — linear graph with the `add_messages` reducer, conditional edges for evaluate/fallback routing, checkpointing with MongoDB (`thread_id`, streaming)
- **[COT-TOOL-AGENT.md](COT-TOOL-AGENT.md)** — build an agent from scratch: START → PLAN → TOOL → OBSERVE → OUTPUT loop, Pydantic structured output, weather tool, tool-safety warning, comparison with native tool calling
- **[MEMORY-AGENT-MEM0.md](MEMORY-AGENT-MEM0.md)** — long-term memory agent with mem0 (Qdrant vector store, optional Neo4j graph store), per-user memory

**Important questions:** [IMPORTANT-QUESTIONS.md → Agents & LangGraph](../IMPORTANT-QUESTIONS.md#4-agents--langgraph) · [Memory](../IMPORTANT-QUESTIONS.md#5-memory-enabled-agents)

## New: DataFrame Agents
**[DATAFRAME-AGENTS.md](DATAFRAME-AGENTS.md)** — adapted from `generative-ai-mastery/Materials/Multi_dataframe_Agents.ipynb`: pandas DataFrame agents for single and multiple DataFrames, `verbose` debugging, the `allow_dangerous_code=True` security warning, and DataFrame agents vs text-to-SQL.

## Complementary Resources

- Progressive notebooks: [sourangshupal/langraph-tutorials](https://github.com/sourangshupal/langraph-tutorials)
- Hands-on + diagrams: [d-hackmt/langgraph-life](https://github.com/d-hackmt/langgraph-life)
- **Codebasics practical companions:** [CODEBASICS-PRACTICAL-COMPANIONS.md](CODEBASICS-PRACTICAL-COMPANIONS.md)
- Clean concept extract (hybrid RAG, LangGraph + MCP, multi-agent, GraphRAG): [PYTHON-FOR-GENAI-CONCEPTS.md](https://github.com/yash9614/agentic-ai-learning-path/blob/main/reference/PYTHON-FOR-GENAI-CONCEPTS.md)

## Telusko Course Mapping

- `LangChain Tools and Agents`, `Tool Calling (Part-2)`
- `Getting Started with LangGraph 17-10-2026`
- `Types of Graphs` series (18-10 through Part 4)
- `Advance LangGraph 14-11-2026` and `(part - 2) 15-11-2026` (agents project)
- `Agents in Langgraph 21-11-2026` (programs 1–21: streaming modes, human approval, plan-and-execute, supervisor, handoffs, orchestrator-workers, deep agent)
- `Agentic AI Final Project 22-11-2026` (multi-agent supervisor + RAG with pgvector + MCP tools + short/long-term memory in Postgres + FastAPI + frontend)

## Must-Do Notebooks

1. [getting-started-langgraph.ipynb](getting-started-langgraph.ipynb)
2. [langgraph-chatbot-with-tools.ipynb](langgraph-chatbot-with-tools.ipynb) ← Highest priority
3. Codebasics LangGraph crash course (1–5 + HITL) via [CODEBASICS-PRACTICAL-COMPANIONS.md](CODEBASICS-PRACTICAL-COMPANIONS.md)

## What you should be able to do

- Build a graph that decides when to call a tool.
- Stream intermediate steps.
- Add a new tool and update the graph.
- Handle parallel writes with a reducer and pause for human approval.
- Implement at least one classic workflow pattern (e.g. orchestrator-worker).
- Understand a multi-agent supervisor that routes to specialists (RAG, tools via MCP, per-user store).

**Next:** Advanced projects. For deeper agentic patterns see the companion [agentic-ai-learning-path](https://github.com/yash9614/agentic-ai-learning-path).

**Related practice:** [Agent loop & memory diagrams](../ARCHITECTURE-DIAGRAMS.md#6-agent-loop-with-tools) · [Mock Interview Track B](../MOCK-INTERVIEWS-AND-RUBRICS.md#track-b--rag--agents-systems-design-45-min)

## LangChain Cross-Repo: Agents, Middleware & Deep Agents

[LANGCHAIN-AGENTS-MIDDLEWARE-AND-DEEP-AGENTS.md](LANGCHAIN-AGENTS-MIDDLEWARE-AND-DEEP-AGENTS.md) — agent evolution from legacy prompt-based ReAct to `create_agent` and Deep Agents, `@tool` definitions, the `eval` calculator pitfall with an AST-based alternative, `bind_tools`, the manual tool loop, memory per `thread_id`, streaming steps, structured output, middleware hooks and built-ins (human approval pause/resume, summarization `trigger`/`keep`, retries, PII, dynamic model/prompt/tool selection), agent architectures, and CrewAI vs LangGraph.

Sources: [sourangshupal/genai-langchain-tutorials](https://github.com/sourangshupal/genai-langchain-tutorials) (Sourangshu Pal, Krish Naik Academy), [telusko-aliens/agentic-ai-engineering-with-python](https://github.com/telusko-aliens/agentic-ai-engineering-with-python) (Telusko), and [yash9614/agentic-ai-learning-path](https://github.com/yash9614/agentic-ai-learning-path). Interview questions: [IMPORTANT-QUESTIONS.md §16](../IMPORTANT-QUESTIONS.md#16-langchain-10-runnables-retrieval--agents-cross-repo).

## RAG Bootcamp: LangGraph RAG Architectures & LangSmith Evaluation

- [LANGGRAPH-RAG-ARCHITECTURES-AND-LANGSMITH-EVAL.md](LANGGRAPH-RAG-ARCHITECTURES-AND-LANGSMITH-EVAL.md) — RAG as a LangGraph graph and the modular end-to-end project, agentic RAG with retriever tools, Corrective RAG, Adaptive RAG, self-reflection, iterative retrieval, chain-of-thought and query-planning RAG, multi-source answer synthesis, RAG with persistent memory, multi-agent RAG patterns, guardrails, an LLM gateway with LiteLLM, and LangSmith tracing, datasets and evaluators.
- Source: [yash9614/Ultimate-gar-Bootcamp-Using-angchain-angGraph-Lngsmith](https://github.com/yash9614/Ultimate-gar-Bootcamp-Using-angchain-angGraph-Lngsmith) (RAG bootcamp course dump). Questions: [IMPORTANT-QUESTIONS.md §18](../IMPORTANT-QUESTIONS.md#18-rag-bootcamp-important-rag-concepts-langgraph-rag--langsmith-answered).

## Latest GenAI Trends (December 2026)
- [Context engineering for agents, MCP & A2A overview, guardrails & prompt-injection defenses](../02-LangChain-Basics/CONTEXT-ENGINEERING-AND-MODERN-POST-TRAINING.md)
- [Modern inference & serving: prefix caching, structured outputs, speculative decoding](../05-Advanced-Projects/MODERN-INFERENCE-AND-SERVING.md)

## Review Additions: LangGraph Depth, MCP & A2A, OpenAI Agents SDK
- **[LangGraph Workflows §4–10](LANGGRAPH-WORKFLOWS-CHECKPOINTING.md#4-parallel-fan-out-and-reducers)** — parallel fan-out + reducer, `interrupt()` / `Command(resume=...)`, subgraphs, `Command` / `Send` map-reduce, SQLite & Postgres checkpointers, sync/async streaming.
- **[MCP-AND-A2A.md](MCP-AND-A2A.md)** — MCP tools/resources/prompts, runnable FastMCP server + client, LangChain MCP adapters, security checklist, A2A overview.
- **[OPENAI-AGENTS-SDK.md](OPENAI-AGENTS-SDK.md)** — Agent, Runner, function tools, handoffs, guardrails, sessions, tracing, running on Groq.

## Bootcamp-Inspired Memory and Guardrail Starters

- [Starter 09 — memory-augmented RAG](../starter-templates/09_memory_augmented_rag.py) and [Memory-Augmented RAG Starter](MEMORY-AGENT-MEM0.md#memory-augmented-rag-starter), inspired by [Assignment-06](https://github.com/sunnysavita10/Full-Stack-GenAI-Bootcamp-1.0/tree/main/Assignment-06-memory_augmented_rag_assignment).
- [Starter 13 — offline guardrail checks](../starter-templates/13_guardrails_offline_checks.py) and [Offline Guardrail Checks §13](LANGGRAPH-RAG-ARCHITECTURES-AND-LANGSMITH-EVAL.md#13-offline-guardrail-checks), inspired by [Class 56](https://github.com/sunnysavita10/Full-Stack-GenAI-Bootcamp-1.0/tree/main/Class-56-31-Oct-2026-Guradrails-and-Security-Part-1).
- Overlap topic, link only: [Class 42 Groq tool calling](https://github.com/sunnysavita10/Full-Stack-GenAI-Bootcamp-1.0/tree/main/Class-42-29-and-30-Aug-2026-tool-calling-methods-and-agent-with-tool-calling).

Source: Sunny Savita's [Full-Stack GenAI Bootcamp](https://github.com/sunnysavita10/Full-Stack-GenAI-Bootcamp-1.0). It has no license, so the folders are linked and the code here is original.

## LLM Security: OWASP Top 10, Jailbreaks and Browser Agents
**[LLM-SECURITY-OWASP-AND-BROWSER-AGENTS.md](LLM-SECURITY-OWASP-AND-BROWSER-AGENTS.md)** — OWASP 2026 risks, jailbreak defenses and controls for computer-use agents.  
**Important questions:** [IMPORTANT-QUESTIONS.md](../IMPORTANT-QUESTIONS.md#llm-security-and-browser-agents)
